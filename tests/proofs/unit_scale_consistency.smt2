; Proves NIfTI spatial unit scaling consistency between CT and label maps in QF_LRA.
(set-logic QF_LRA)

(declare-const s_raw Real)
(declare-const scale_ct Real)
(declare-const scale_lbl Real)
(declare-const s_ct_raw Real)
(declare-const s_lbl_raw Real)

(define-fun scale_mm () Real 1.0)
(define-fun scale_meter () Real 1000.0)
(define-fun scale_micron () Real (/ 1.0 1000.0))

; Valid scales correspond to unit codes {0, 1, 2, 3}.
(assert (or (= scale_ct scale_mm) (= scale_ct scale_meter) (= scale_ct scale_micron)))
(assert (or (= scale_lbl scale_mm) (= scale_lbl scale_meter) (= scale_lbl scale_micron)))

; Case A: equal raw spacing (> 1e-5 / 999) in mm vs meter differs in mm by more than atol = 1e-5.
(assert (> s_raw (/ 1.0 99900000.0)))
(define-fun diff_mm_meter () Real (- (* s_raw scale_meter) (* s_raw scale_mm)))

; Case B: if CT and label grid have equal physical mm coordinates, they agree exactly (<= 1e-5).
(define-fun ct_mm () Real (ite (= scale_ct scale_meter) (* 1000.0 s_ct_raw)
                           (ite (= scale_ct scale_micron) (* (/ 1.0 1000.0) s_ct_raw)
                                                          s_ct_raw)))
(define-fun lbl_mm () Real (ite (= scale_lbl scale_meter) (* 1000.0 s_lbl_raw)
                            (ite (= scale_lbl scale_micron) (* (/ 1.0 1000.0) s_lbl_raw)
                                                            s_lbl_raw)))
(assert (= ct_mm lbl_mm))

(assert (or
    (<= diff_mm_meter (/ 1.0 100000.0))
    (not (= (- ct_mm lbl_mm) 0.0))
))

(check-sat)
