from .lstnet import LSTNet
from .patchtst import PatchTST
from .transformer import LoadTransformer


def build_model(name: str, cfg: dict, n_features: int):
    d = cfg["data"]
    if name == "transformer":
        m = cfg["transformer"]
        return LoadTransformer(n_features=n_features, horizon=d["horizon"], d_model=m["d_model"],
                               n_heads=m["n_heads"], n_enc=m["n_encoder_layers"],
                               n_dec=m["n_decoder_layers"], d_ff=m["d_ff"],
                               dropout=m["dropout"], norm_first=m["norm_first"])
    if name == "patchtst":
        m = cfg["patchtst"]
        return PatchTST(input_len=d["input_hours"], horizon=d["horizon"], patch_len=m["patch_len"],
                        stride=m["stride"], d_model=m["d_model"], n_heads=m["n_heads"],
                        n_layers=m["n_layers"], d_ff=m["d_ff"], dropout=m["dropout"])
    if name == "lstnet":
        m = cfg["lstnet"]
        return LSTNet(input_len=d["input_hours"], horizon=d["horizon"], hid_cnn=m["hid_cnn"],
                      hid_rnn=m["hid_rnn"], hid_skip=m["hid_skip"], cnn_kernel=m["cnn_kernel"],
                      skip=m["skip"], highway_window=m["highway_window"], dropout=m["dropout"])
    raise ValueError(f"Unknown model {name!r}")
