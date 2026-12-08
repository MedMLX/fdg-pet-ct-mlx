; Proves that guarding suv_mean + suv_std against IEEE-754 float32 infinity
; guarantees clamped non-negative addition remains finite and >= 0 in QF_FP.
(set-logic QF_FP)

(declare-const suv_mean Float32)
(declare-const suv_std Float32)

(define-fun max_f32 () Float32 (fp #b0 #b11111110 #b11111111111111111111111))
(define-fun zero_f32 () Float32 (fp #b0 #b00000000 #b00000000000000000000000))
(define-fun raw_sum () Float32 (fp.add RNE suv_mean suv_std))
(define-fun clamped () Float32 (fp.max raw_sum zero_f32))

(assert (fp.geq suv_mean zero_f32))
(assert (fp.geq suv_std zero_f32))
(assert (fp.leq suv_mean max_f32))
(assert (fp.leq suv_std max_f32))
(assert (not (fp.isInfinite raw_sum)))

; Negate: clamped is finite, non-NaN, and >= 0.
(assert (or
    (fp.isInfinite clamped)
    (fp.isNaN clamped)
    (fp.lt clamped zero_f32)
))

(check-sat)
