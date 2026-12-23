"""Make record_sp.py read the MLP width off the checkpoint instead of assuming 256.

The distilled checkpoints are 768 wide now, and a hard-coded make_actor(KIN_DIM) fails with a
size mismatch that only shows up when the recorder tries to load the weights.
"""
import io

P = "record_sp.py"
s = io.open(P, encoding="utf-8").read()
old = '    net = make_actor(KIN_DIM)\n    net.load_state_dict(ck["nets"][tag])'
new = ('    net = make_actor(KIN_DIM, ck["nets"][tag]["l1.weight"].shape[0])  '
       '# the width is whatever the checkpoint was trained with\n'
       '    net.load_state_dict(ck["nets"][tag])')
assert old in s, "pattern not found"
s = s.replace(old, new)
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("patched record_sp.py")
