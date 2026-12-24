// tile_sums (solver.wgsl) with its shape fixed, as solver.inc's tile_sums<NA, NB>:
// constant loop bounds, so the sums can stay in registers. The same additions in the
// same order. A template: the host replaces $NA and $NB, once per shape that
// schur_tiles_body names.

fn tile_sums_$NA_$NB(e0: u32, e1: u32, i: u32) -> array<f32, $NA * $NB> {
  var acc: array<f32, $NA * $NB>;
  for (var e = e0 + i; e < e1; e += kTileThreads) {
    let ka = ldu(a.entries + 3u * e);
    let kb = ldu(a.entries + 3u * e + 1u);
    let info = ldu(a.entries + 3u * e + 2u);
    let ra = i32(info & 3u);
    let rb = i32((info >> 2u) & 3u);
    if (((info >> 4u) & 1u) != 0u) {
      var F = factor(ka);
      let J = at(a.fJ, F.joff);
      let ba = F.base[ra];
      let bb = F.base[rb];
      for (var row = 0; row < F.rows; row++) {
        for (var x = 0; x < $NA; x++) {
          for (var y = 0; y < $NB; y++) {
            acc[x * $NB + y] += ld(at(J, row * F.cols + ba + x)) * ld(at(J, row * F.cols + bb + y));
          }
        }
      }
      continue;
    }
    let kinds = array<i32, 3>(kPose, kIntrinsics, kDepth);
    let a0 = select(0, 2, ra == 2);
    let b0 = select(0, 2, rb == 2);
    if (((info >> 5u) & 1u) != 0u) {
      let k = select(ldu(a.img_list + ka), ldu(a.ib_list + ka), ra == 1);
      var oa = rows_of(kinds[ra], k, false);
      var ob = rows_of(kinds[rb], k, false);
      for (var row = max(a0, b0); row < min(oa.n, ob.n); row++) {
        for (var x = 0; x < $NA; x++) {
          for (var y = 0; y < $NB; y++) { acc[x * $NB + y] += oa.J[row][x] * ob.J[row][y]; }
        }
      }
    }
    if (((info >> 7u) & 1u) != 0u) {  // the own terms of the intrinsics run that ka starts
      let k0 = ldu(a.ib_list + ka);
      for (var q = ka; q < a.nobs; q++) {
        let k = ldu(a.ib_list + q);
        if (ldi(a.o_pt + k) != ldi(a.o_pt + k0) || ldi(a.o_intr + k) != ldi(a.o_intr + k0)) { break; }
        var o = rows_of(kIntrinsics, k, false);
        for (var row = 0; row < o.n; row++) {
          for (var x = 0; x < $NA; x++) {
            for (var y = 0; y < $NB; y++) { acc[x * $NB + y] += o.J[row][x] * o.J[row][y]; }
          }
        }
      }
    }
    if (((info >> 6u) & 1u) == 0u) { continue; }
    let G = a.Go + schur_e_offset(ra, ka);
    let Eb = a.Eo + schur_e_offset(rb, kb);
    var g: array<f32, 3 * $NA>;
    var eb: array<f32, 3 * $NB>;
    for (var c = 0u; c < 3u * $NAu; c++) { g[c] = ld(G + c); }
    for (var c = 0u; c < 3u * $NBu; c++) { eb[c] = ld(Eb + c); }
    for (var x = 0; x < $NA; x++) {
      for (var y = 0; y < $NB; y++) {
        acc[x * $NB + y] -= g[3 * x] * eb[3 * y] + g[3 * x + 1] * eb[3 * y + 1] + g[3 * x + 2] * eb[3 * y + 2];
      }
    }
  }
  return acc;
}
