// Memory that other programs need. Included by engine.cpp behind free_pass.h.
//
// The engine plans its memory when it opens, but people start other programs later. When nothing is left, the system takes the memory that has not been used for
// the longest time: macOS compresses it, others write it to the disk. A pass reads all weights, always in the same order, so what has not been used for longest is
// what it needs next. If one gigabyte is missing, nearly all of the weights go out and come back in every pass, and it takes ten times as long. So the engine gives
// up what is missing by itself: some matrices leave the memory, and every pass reads these, and no others, from the disk while it works on those before them.
// All matrices of the layers can leave but keys and values (Engine::rank). They come home when there is memory again. So do those that had no room at the start,
// where the system says when it is short of memory (macOS): there the engine opens with what no program holds, and then takes one gigabyte after the other from
// programs that rest. Elsewhere they stay on the disk. What a pass computes stays the same, bit for bit. When matrices should move is decided in balance.h.
//
// The weights can also be held in memory (gx_hold). Then the system cannot take them. It takes what other programs have not used for long, and those programs are slow
// when they need it again; whoever wants this has to ask for it. Matrices come home then even if the system says that it is short of memory, unless that would bring it
// near to being critical. When it says that it is, they leave in large steps, one before every pass.
#pragma once

struct Thrift {
    Engine &e;
    Balance rule;
    bool told = false;                                                            // that nothing is left to give
    double waited = 0, ended = 0;                                                 // the clock of the reader's waiting at the last look; when the last pass ended, 0: not known

    explicit Thrift(Engine &e) : e(e) {}

    // ---- which ones
    // How far a matrix is from the next one on the disk, in bytes of the pass, which begins again behind its end.
    double alone(size_t i) const {
        std::vector<double> at;
        double all = 0, least = 1e18;
        for (const Stored &x : e.stored) at.push_back(all), all += x.bytes;
        for (size_t j = 0; j < at.size(); j++) if (j != i && e.stored[j].streamed) { const double d = std::abs(at[i] - at[j]); least = std::min(least, std::min(d, all - d)); }
        return least;
    }
    // The next one to leave: of the lowest rank, far from the others. The next one to come home: of the highest rank, close to others.
    Stored *next(bool home) const {
        Stored *best = 0;
        double score = 0;
        for (size_t i = 0; i < e.stored.size(); i++) {
            Stored &x = e.stored[i];
            const int r = Engine::rank(x);
            if (r < 0 || x.streamed != home || x.coming || (home && !x.home)) continue;
            const double s = (home ? 1e18 : -1e18) * 2 * r + (home ? -1 : 1) * alone(i);
            if (!best || s > score) best = &x, score = s;
        }
        return best;
    }

    // ---- the change, between two passes
    // Matrices leave until the engine takes at least so many bytes less, or come home until it takes so many more, as long as there are any. They move in multiples of
    // the reader's slots, which go round, and the slots have to be as large as the largest of them. Here they are chosen and marked. Returns the bytes that are free
    // then, or those that come home.
    size_t choose(size_t bytes, bool home, std::vector<Stored *> &list) {
        long sum = 0;                                                             // of the matrices
        const auto slots = [&] { return (long)(e.largest_streamed() * Stream::SLOTS); };
        const long had = slots();
        const auto change = [&] { return home ? sum + slots() - had : sum - slots() + had; };
        while (change() < (long)bytes || list.size() % Stream::SLOTS) {
            Stored *const x = next(home);
            if (!x) break;
            x->streamed = !home, sum += Engine::pages(x->held()), list.push_back(x);
        }
        while (list.size() % Stream::SLOTS || (list.size() && !home && change() <= 0)) sum -= Engine::pages(list.back()->held()), list.back()->streamed = home, list.pop_back();
        return list.empty() ? 0 : home ? sum : change();
    }
    // The memory of one that leaves.
    void release(Stored &x) {
        e.let_go(x.home, Engine::pages(x.held()));
        if (x.fades) system_::drop(x.home); else system_::release(x.home, Engine::place_bytes(x));
    }
    // From now on the passes find them at their new place. filled: they are there already.
    void change_over(const std::vector<Stored *> &list, bool home, bool filled) {
        long sum = 0;
        for (Stored *x : list) sum += Engine::pages(x->held()), x->streamed = !home, x->coming = false;
        e.pool.gather();                                                          // no thread is left in an old pass
        e.stream.stop();
        if (!home) for (Stored *x : list) release(*x);
        e.number();
        if (home) for (Stored *x : list) { if (!filled) fill(*x); e.settle(*x); }
        e.weights_bytes += home ? sum : -sum;
        e.link();
        if (e.fading) e.fading->list();
        if (e.stages) e.stages->cut_all();
        if (e.stream.items.size()) e.stream.start();
    }
    void fill(Stored &x) { if (x.fades) system_::keep(x.home); e.prepare(x); }
    size_t move(size_t bytes, bool home) {
        std::vector<Stored *> list;
        const size_t result = choose(bytes, home, list);
        if (result) change_over(list, home, false);
        return result;
    }

    // ---- coming home while passes go on
    // If nothing is free, a gigabyte takes a system up to four seconds, because first it has to put away memory of other programs. So a thread of its own fills the places at
    // home while the passes still read the same matrices from the disk. They change over between two passes, in some milliseconds.
    std::vector<Stored *> coming;
    std::thread carrier;
    std::atomic<bool> there{false}, stop{false};

    size_t send_for(size_t bytes) {
        const size_t result = choose(bytes, true, coming);
        for (Stored *x : coming) x->streamed = x->coming = true;
        there = stop = false;
        if (result) carrier = std::thread([this] {
            Engine::helpers() = 2;                                                 // the pass needs the cores
            for (Stored *x : coming) if (!stop) fill(*x);
            there = true;
        });
        return result;
    }
    void arrive() {
        carrier.join();
        change_over(coming, true, true), coming.clear();
    }
    // They stay on the disk after all. Returns the bytes that are free again.
    size_t cancel() {
        if (coming.empty()) return 0;
        size_t bytes = 0;
        stop = true, carrier.join();
        for (Stored *x : coming) release(*x), x->coming = false, bytes += Engine::pages(x->held());
        coming.clear();
        return bytes;
    }

    // ---- when. Before every pass; now: seconds. real: a change takes time, which is not a made-up one
    void look(const system_::Memory &m, double now, bool real = true) {
        if (there && coming.size()) arrive(), rule.arrived(now);
        const double w = e.clock[13], lost = w >= waited ? w - waited : w;        // the clock may have been read and set to zero
        waited = w;
        e.keep_context();
        size_t away = 0, read = 0;
        for (const Stored &x : e.stored) if (x.streamed) read += x.bytes, away += x.home && Engine::rank(x) >= 0 ? Engine::pages(x.held()) : 0;
        const size_t taken = e.weights_bytes + e.other_bytes, limit = !e.later ? ~(size_t)0 : e.later - std::min(e.later, taken);
        const size_t again = e.fading ? e.fading->again.exchange(0, std::memory_order_relaxed) : 0, loose = e.fading ? e.fading->may_go() : 0;
        system_::Memory seen = m;
        seen.free -= std::min(seen.free, loose);                                   // what the system may take back from us counts as free there
        const double step = rule.look(seen, {coming.empty() ? away : 0, limit, again, e.hold == Engine::HELD, lost, e.disk_rate ? read / e.disk_rate : 0, ended ? now - ended : 0}, now);
        if (!step) return;
        const double start = ::now();
        const size_t bytes = coming.size() ? cancel() : step > 0 && real ? send_for((size_t)step) : move((size_t)std::abs(step), step > 0);
        if (!bytes && step < 0 && !told) {
            fprintf(stderr, "engine: the system takes the weights out of memory in every pass and brings them back, and none are left that could stay on the disk. Other programs need the memory: close some, or this stays slow\n");
            told = true;
        }
        rule.moved(bytes, step > 0, real ? now + ::now() - start : now);
    }
};
