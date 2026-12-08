; Proves CT attenuation clip bounds, scatter/randoms fraction range, and
; nonnegativity of clamped acquisition counts in QF_LRA.
(set-logic QF_LRA)

(declare-const hu Real)
(declare-const scatter Real)
(declare-const randoms Real)
(declare-const lam_plus_noise Real)

(define-fun shifted () Real (/ (+ hu 1000.0) 1000.0))
(define-fun mu () Real (ite (< shifted 0.0) 0.0 (ite (> shifted 3.0) 3.0 shifted)))
(define-fun floor_fraction () Real (+ scatter randoms))
(define-fun counts () Real (ite (> lam_plus_noise 0.0) lam_plus_noise 0.0))

(assert (and (>= scatter 0.0) (<= scatter 1.0)))
(assert (and (>= randoms 0.0) (<= randoms 1.0)))

; Negate: 0 <= mu <= 3, 0 <= floor_fraction <= 2, counts >= 0.
(assert (or
    (< mu 0.0)
    (> mu 3.0)
    (< floor_fraction 0.0)
    (> floor_fraction 2.0)
    (< counts 0.0)
))

(check-sat)
