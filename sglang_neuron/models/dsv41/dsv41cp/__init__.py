# tree guard: a test launched for tree BS_TREE must import this package from that tree (a hard-coded
# sys.path to the master tree silently ran master code in two profile runs)
import os as _os

_t = _os.environ.get("BS_TREE")
if _t and not _os.path.abspath(__file__).startswith(_os.path.abspath(_t) + _os.sep):
    raise ImportError(f"dsv41cp imported from {__file__}, expected the tree BS_TREE={_t}")
