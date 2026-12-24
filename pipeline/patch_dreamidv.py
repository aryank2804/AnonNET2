import sys
from pathlib import Path
R = Path(sys.argv[1])

def patch(rel, old, new):
    p = R / rel
    s = p.read_text()
    if new in s:
        return print("already patched:", rel)
    assert old in s, f"patch target not found in {rel}"
    p.write_text(s.replace(old, new, 1))
    print("patched:", rel)

p = R / "dreamidv_wan/modules/attention.py"
if "# SDPA override" not in p.read_text():
    p.write_text(p.read_text() + """

# SDPA override
def flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None,
                    q_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
                    dtype=torch.bfloat16, version=None):
    outs = []
    for i in range(q.size(0)):
        n = k.size(1) if k_lens is None else int(k_lens[i])
        o = torch.nn.functional.scaled_dot_product_attention(
            q[i:i+1].transpose(1, 2).to(dtype),
            k[i:i+1, :n].transpose(1, 2).to(dtype),
            v[i:i+1, :n].transpose(1, 2).to(dtype))
        outs.append(o.transpose(1, 2))
    return torch.cat(outs).contiguous().to(q.dtype)
""")
    print("patched: attention.py")

patch("express_adaption/media_pipe/__init__.py",
      "verts_arr = verts_arr - verts_arr[min_bs_idx] + ref_face_result['lmks3d']",
      """if os.environ.get('DREAMIDV_RETARGET', 'neutral') != 'off':
            verts_arr = verts_arr - verts_arr[min_bs_idx] + ref_face_result['lmks3d']""")
