// The names of the AVX-512 instructions for the functions of a namespace VECTORS that work alike. Included by avx2.h and neon.h.
#undef _mm512_setr_ps
#undef _mm512_setr_epi32
#define __m512 VECTORS::F
#define __m512i VECTORS::I
#define __m512bh VECTORS::I
#define _mm512_set1_ps VECTORS::set1_ps
#define _mm512_setzero_ps VECTORS::setzero_ps
#define _mm512_setr_ps VECTORS::setr_ps
#define _mm512_load_ps VECTORS::load_ps
#define _mm512_loadu_ps VECTORS::loadu_ps
#define _mm512_store_ps VECTORS::store_ps
#define _mm512_storeu_ps VECTORS::storeu_ps
#define _mm512_add_ps VECTORS::add_ps
#define _mm512_sub_ps VECTORS::sub_ps
#define _mm512_mul_ps VECTORS::mul_ps
#define _mm512_div_ps VECTORS::div_ps
#define _mm512_max_ps VECTORS::max_ps
#define _mm512_min_ps VECTORS::min_ps
#define _mm512_fmadd_ps VECTORS::fmadd_ps
#define _mm512_fmsub_ps VECTORS::fmsub_ps
#define _mm512_fnmadd_ps VECTORS::fnmadd_ps
#define _mm512_abs_ps VECTORS::abs_ps
#define _mm512_roundscale_ps(x, how) VECTORS::round_ps(x)
#define _mm512_scalef_ps VECTORS::scalef_ps
#define _mm512_reduce_add_ps VECTORS::reduce_add_ps
#define _mm512_reduce_max_ps VECTORS::reduce_max_ps
#define _mm512_cvtss_f32 VECTORS::cvtss_f32
#define _mm512_cvtph_ps VECTORS::cvtph_ps
#define _mm512_cmp_ps_mask(x, y, how) VECTORS::cmp_ps_mask<how>(x, y)
#define _mm512_set1_epi8 VECTORS::set1_epi8
#define _mm512_set1_epi16 VECTORS::set1_epi16
#define _mm512_set1_epi32 VECTORS::set1_epi32
#define _mm512_set1_epi64 VECTORS::set1_epi64
#define _mm512_setzero_si512 VECTORS::setzero_si512
#define _mm512_load_si512 VECTORS::load_si512
#define _mm512_loadu_si512 VECTORS::loadu_si512
#define _mm512_store_si512 VECTORS::store_si512
#define _mm512_storeu_si512 VECTORS::storeu_si512
#define _mm512_setr_epi32 VECTORS::setr_epi32
#define _mm512_set_epi64 VECTORS::set_epi64
#define _mm512_add_epi8 VECTORS::add_epi8
#define _mm512_add_epi16 VECTORS::add_epi16
#define _mm512_add_epi32 VECTORS::add_epi32
#define _mm512_sub_epi8 VECTORS::sub_epi8
#define _mm512_sub_epi32 VECTORS::sub_epi32
#define _mm512_subs_epi16 VECTORS::subs_epi16
#define _mm512_mulhrs_epi16 VECTORS::mulhrs_epi16
#define _mm512_mullo_epi32 VECTORS::mullo_epi32
#define _mm512_min_epi32 VECTORS::min_epi32
#define _mm512_max_epi32 VECTORS::max_epi32
#define _mm512_packs_epi32 VECTORS::packs_epi32
#define _mm512_packs_epi16 VECTORS::packs_epi16
#define _mm512_unpacklo_epi8 VECTORS::unpacklo_epi8
#define _mm512_unpackhi_epi8 VECTORS::unpackhi_epi8
#define _mm512_unpacklo_epi16 VECTORS::unpacklo_epi16
#define _mm512_unpackhi_epi16 VECTORS::unpackhi_epi16
#define _mm512_unpacklo_epi32 VECTORS::unpacklo_epi32
#define _mm512_unpackhi_epi32 VECTORS::unpackhi_epi32
#define _mm512_unpacklo_epi64 VECTORS::unpacklo_epi64
#define _mm512_unpackhi_epi64 VECTORS::unpackhi_epi64
#define _mm512_shuffle_epi8 VECTORS::shuffle_epi8
#define _mm512_and_si512 VECTORS::and_si512
#define _mm512_or_si512 VECTORS::or_si512
#define _mm512_xor_si512 VECTORS::xor_si512
#define _mm512_slli_epi16 VECTORS::slli_epi16
#define _mm512_srli_epi16 VECTORS::srli_epi16
#define _mm512_slli_epi32 VECTORS::slli_epi32
#define _mm512_srli_epi32 VECTORS::srli_epi32
#define _mm512_srai_epi32 VECTORS::srai_epi32
#define _mm512_srli_epi64 VECTORS::srli_epi64
#define _mm512_sll_epi32 VECTORS::sll_epi32
#define _mm512_bslli_epi128(x, n) VECTORS::bslli_epi128<n>(x)
#define _mm512_srlv_epi16 VECTORS::srlv_epi16
#define _mm512_ternarylogic_epi32(x, y, z, how) VECTORS::ternarylogic<how>(x, y, z)
#define _mm512_ternarylogic_epi64(x, y, z, how) VECTORS::ternarylogic<how>(x, y, z)
#define _mm512_dpbusd_epi32 VECTORS::dpbusd_epi32
#define _mm512_reduce_add_epi32 VECTORS::reduce_add_epi32
#define _mm512_i32gather_epi32 VECTORS::i32gather_epi32
#define _mm512_castsi512_ps VECTORS::castsi512_ps
#define _mm512_castps_si512 VECTORS::castps_si512
#define _mm512_cvtepi32_ps VECTORS::cvtepi32_ps
#define _mm512_cvtps_epi32 VECTORS::cvtps_epi32
#define _mm512_castsi512_si256 VECTORS::castsi512_si256
#define _mm512_castsi512_si128 VECTORS::castsi512_si128
#define _mm512_extracti64x4_epi64(x, n) VECTORS::extracti64x4_epi64<n>(x)
#define _mm512_extracti32x4_epi32(x, n) VECTORS::extracti32x4_epi32<n>(x)
#define _mm512_cvtepi8_epi32 VECTORS::cvtepi8_epi32
#define _mm512_cvtepu8_epi16 VECTORS::cvtepu8_epi16
#define _mm512_cvtepu16_epi32 VECTORS::cvtepu16_epi32
#define _mm512_cvtsepi32_epi8 VECTORS::cvtsepi32_epi8
#define _mm512_test_epi8_mask VECTORS::test_epi8_mask
#define _mm512_cmplt_epi32_mask VECTORS::cmplt_epi32_mask
#define _mm512_maskz_mov_epi16 VECTORS::maskz_mov_epi16
#define _mm512_maskz_add_epi32 VECTORS::maskz_add_epi32
#define _mm512_mask_broadcast_i32x4 VECTORS::mask_broadcast_i32x4
#define _mm512_mask_storeu_epi8 VECTORS::mask_storeu_epi8
#define _mm512_mask_compressstoreu_epi32 VECTORS::mask_compressstoreu_epi32
#define _mm512_mask_compressstoreu_ps VECTORS::mask_compressstoreu_ps
#define _mm512_cvtne2ps_pbh VECTORS::cvtne2ps_pbh
#define _mm512_dpbf16_ps VECTORS::dpbf16_ps
#define _mm512_permutexvar_epi8 VECTORS::permutexvar_epi8
#define _mm512_permutex2var_epi8 VECTORS::permutex2var_epi8
#define _kortestz_mask64_u8(x, y) (!((x) | (y)))
#define _cvtmask64_u64(x) ((uint64_t)(x))
#define _mm512_adds_epi16 VECTORS::adds_epi16
#define _mm512_packus_epi32 VECTORS::packus_epi32
#define _mm512_packus_epi16 VECTORS::packus_epi16
#define _mm512_srl_epi32 VECTORS::srl_epi32
#define _mm512_set_epi32 VECTORS::set_epi32
#define _mm512_mask_mov_ps VECTORS::mask_mov_ps
#define _mm512_maskz_mov_ps VECTORS::maskz_mov_ps
#define _mm512_maskz_loadu_ps VECTORS::maskz_loadu_ps
#define _mm512_mask_add_ps VECTORS::mask_add_ps
#define _mm512_mask_sub_ps VECTORS::mask_sub_ps
#define _mm512_mask_mul_ps VECTORS::mask_mul_ps
#define _mm512_mask_max_ps VECTORS::mask_max_ps
#define _mm512_mask_cmp_ps_mask(m, x, y, how) ((__mmask16)((m) & VECTORS::cmp_ps_mask<how>(x, y)))
#define _mm512_permute_ps(x, how) VECTORS::permute_ps<how>(x)
#define _mm512_shuffle_f32x4(x, y, how) VECTORS::shuffle_f32x4<how>(x, y)
#define _mm512_cvtepu32_ps VECTORS::cvtepu32_ps
#define _mm512_getexp_ps VECTORS::getexp_ps
#define _mm512_getmant_ps(x, from, sign) VECTORS::getmant_ps(x)
#define _mm512_cvtepu8_epi32 VECTORS::cvtepu8_epi32
#define _mm512_cvtsepi32_epi16 VECTORS::cvtsepi32_epi16
#define _mm512_cvtepi32_epi8 VECTORS::cvtepi32_epi8
#define _mm512_cmpge_epi32_mask VECTORS::cmpge_epi32_mask
#define _mm512_movepi8_mask VECTORS::movepi8_mask
