; Proves 1-D conv1d Gaussian blur kernel bounds, zero-padding shape preservation,
; and slabbed z-chunking bounds in pure QF_LIA.
(set-logic QF_LIA)

(declare-const radius Int)
(declare-const axis_len Int)
(declare-const z_dim Int)
(declare-const depth Int)
(declare-const start Int)
(declare-const batch_offset Int)
(declare-const batch_stride Int)
(declare-const inner_idx Int)
(declare-const total_batch Int)

(define-fun kernel_len () Int (+ (* 2 radius) 1))
(define-fun pad () Int (div kernel_len 2))
(define-fun out_len () Int (+ (- (+ axis_len (* 2 pad)) kernel_len) 1))
(define-fun slab_end () Int (ite (< (+ start depth) z_dim) (+ start depth) z_dim))

; Validated domain assumptions:
; 1. radius is bounded in [1, 4096] by MAX_BLUR_RADIUS.
(assert (and (>= radius 1) (<= radius 4096)))
; 2. 3-D volume axes are positive.
(assert (>= axis_len 1))
(assert (>= z_dim 1))
(assert (>= depth 1))
(assert (and (>= start 0) (< start z_dim)))
; 3. 2-variable linear stride inductive invariants for flattening (B0, B1) -> B:
(assert (>= batch_stride 1))
(assert (and (>= inner_idx 0) (< inner_idx batch_stride)))
(assert (>= batch_offset 0))
(assert (<= (+ batch_offset batch_stride) total_batch))

; Negate the conjunction of invariants; unsat proves all hold universally.
(assert (or
    (not (= pad radius))
    (< kernel_len 3)
    (> kernel_len 8193)
    (not (= out_len axis_len))
    (<= slab_end start)
    (> slab_end z_dim)
    (< (+ batch_offset inner_idx) 0)
    (>= (+ batch_offset inner_idx) total_batch)
))

(check-sat)
