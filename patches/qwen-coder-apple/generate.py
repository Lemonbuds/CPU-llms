"""Persistent CPU inference for one or more free-form requests, without code execution."""
import argparse
from bench import *
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runtime',type=Path)
    ap.add_argument('--tokens',type=int,default=128,help='Maximum generated tokens, 1 to 512')
    ap.add_argument('--mode',choices=['fast','prefill','base','release','repack'],default='fast')
    ap.add_argument('--jsonl',action='store_true',help='Read one JSON string per line, emit token and timing records')
    a=ap.parse_args()
    if not 1<=a.tokens<=512:ap.error('Token limit must be between 1 and 512')
    os.chdir(a.runtime)
    if sha(Path('3.gguf'))!='724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7':
        ap.error('Unexpected model digest')
    modified=a.mode in ('base','fast')
    if a.mode=='prefill':os.environ['CPU_BACKEND']=str(Path('tile').resolve())
    elif modified:os.environ['CPU_BACKEND']=str(Path('combo').resolve())
    else:os.environ.pop('CPU_BACKEND',None)
    requests=(json.loads(line) for line in sys.stdin if line.strip()) if a.jsonl else [sys.stdin.read()]
    from tempfile import TemporaryFile
    with TemporaryFile(mode='w+') as log:
        p=launch([0 if a.mode!='repack' else 1,int(a.mode!='repack'),256,-1,4,4],log)
        try:
            ready=json.loads(p.stdout.readline())
            if a.mode=='prefill':
                configure(p,-128,4)
            if modified:
                assert ready['i8mm']==1
                configure(p,-128 if a.mode=='fast' else 0,4)
                dots(p,3 if a.mode=='fast' else 0)
            for text in requests:
                if not isinstance(text,str) or not text.strip():ap.error('Expected a nonempty string')
                # Qwen byte-level tokens consume at least one byte.
                if len(chat(text).encode())>=1536:ap.error('Prompt and chat wrapper must fit 1535 UTF-8 bytes')
                z=query(p,chat(text),a.tokens)
                if a.jsonl:print(json.dumps(dict(mode=a.mode,ready=ready,**z)),flush=True)
                else:
                    print(z['text'])
                    print(f"{a.mode} | {z['n']} input, {len(z['ids'])} output | first token {z['ttft']:.1f} ms | wall {z['wall']:.1f} ms",file=sys.stderr)
        finally:
            p.stdin.close()
            if p.wait():
                log.seek(0)
                raise RuntimeError(log.read()[-900:])
if __name__=='__main__':main()
