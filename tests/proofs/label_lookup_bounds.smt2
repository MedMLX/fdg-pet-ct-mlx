; Proves MAISI label lookup clamping keeps indices in [0, size] and routes
; out-of-range IDs to the unclassified_soft_tissue slot in QF_LIA.
(set-logic QF_LIA)

(declare-const label_id Int)
(declare-const table_size Int)

(define-fun clamped_id () Int (ite (< label_id table_size) label_id table_size))

; Preconditions: table_size >= _LOOKUP_MIN (201) and validated label_id >= 0.
(assert (>= table_size 201))
(assert (>= label_id 0))

; Negate: 0 <= clamped_id <= table_size and (label_id >= table_size => clamped_id = table_size).
(assert (or
    (< clamped_id 0)
    (> clamped_id table_size)
    (and (>= label_id table_size) (not (= clamped_id table_size)))
))

(check-sat)
