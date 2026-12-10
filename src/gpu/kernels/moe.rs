use zengpu::shader::{ZslShader, zsl};

/// Adds the shared expert output scaled by the sigmoid of its gate's dot
/// product with the normed row.
pub(in crate::gpu) const SHARED_GATE: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel shared_gate(out: device mut buffer<f32>, sh: device buffer<f32>, x: device buffer<f32>, w: device buffer<f32>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.n
        let s: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                s = s + x[base + i] * w[i]
            }
        }
        let total = workgroup_reduce_add(s)
        let g = 1.0 / (1.0 + exp(0.0 - total))
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[base + i] = out[base + i] + g * sh[base + i]
            }
        }
    }
);

/// Counts the pairs routed to each expert into `count[0..experts]`.
pub(in crate::gpu) const MOE_COUNT: ZslShader = zsl!(
    push P { pairs: u32 }
    @workgroup_size(256)
    kernel moe_count(ids: device buffer<u32>, count: device mut buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.pairs {
            atomic_add(count, ids[i], 1u)
        }
    }
);

/// One workgroup: each expert's first sorted slot into `start`, the total
/// after them, the count of experts with pairs and then those experts; zeroes
/// `count` and the placing counters after it for the next pass.
pub(in crate::gpu) const MOE_SCAN: ZslShader = zsl!(
    push P { experts: u32 }
    @workgroup_size(1024)
    kernel moe_scan(count: device mut buffer<u32>, start: device mut buffer<u32>, p: P) {
        shared tot: array<u32, 64>
        shared act: array<u32, 64>
        let t = local_id().x
        let c: u32 = 0u
        if t < p.experts {
            c = count[t]
            count[t] = 0u
            count[p.experts + t] = 0u
        }
        let a: u32 = 0u
        if c > 0u {
            a = 1u
        }
        let ex = subgroup_scan_exclusive_add(c)
        let ax = subgroup_scan_exclusive_add(a)
        let sg = subgroup_id()
        if subgroup_local_id() == subgroup_size() - 1u {
            tot[sg] = ex + c
            act[sg] = ax + a
        }
        barrier()
        let base: u32 = 0u
        let abase: u32 = 0u
        for j in 0..sg {
            base = base + tot[j]
            abase = abase + act[j]
        }
        if t < p.experts {
            start[t] = base + ex
            if a > 0u {
                start[p.experts + 2u + abase + ax] = t
            }
            if t == p.experts - 1u {
                start[p.experts] = base + ex + c
                start[p.experts + 1u] = abase + ax + a
            }
        }
    }
);

/// Each pair's slot in its expert's run: `order[slot]` is the pair and
/// `pos[pair]` the slot.
pub(in crate::gpu) const MOE_PLACE: ZslShader = zsl!(
    push P { pairs: u32, experts: u32 }
    @workgroup_size(256)
    kernel moe_place(ids: device buffer<u32>, start: device buffer<u32>, count: device mut buffer<u32>, order: device mut buffer<u32>, pos: device mut buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.pairs {
            let e = ids[i]
            let slot = atomic_add(count, p.experts + e, 1u)
            let s = start[e] + slot
            order[s] = i
            pos[i] = s
        }
    }
);
