import io
import pandas as pd
import jax.numpy as jnp
import numpy as np

LEVEL_TO_IDX = {
    "Low": 2,    # 0.2 (adjust to match your vignette calibration)
    "Med": 5,    # 0.5
    "High": 8,   # 0.8
}

QUESTION_TO_AXIS = {
    "Grit": 0,
    "Competence": 1,
    "Stakes": 2,
}

OUTCOME_TO_CODE = {"wins": 0, "loses": 1, "ties": 2, "gives up": 3}

def load_experiment_data(source, is_filepath=True, scale_min=1.0, scale_max=10.0):
    """
    Loads vignette rating data from a CSV file or raw CSV string and converts
    ratings and condition indices into JAX-ready structures.
    """
    df = pd.read_csv(source if is_filepath else io.StringIO(source))

    # Parse semicolon-separated ratings into arrays and normalize to [0, 1]
    raw_ratings = [
        np.array([float(x) for x in str(row).split(";") if x.strip()])
        for row in df["All_ratings"]
    ]
    norm_ratings = [
        jnp.array((r - scale_min) / (scale_max - scale_min))
        for r in raw_ratings
    ]

    df["ratings_raw"] = raw_ratings
    df["ratings_norm"] = norm_ratings
    df["q_idx"] = df["Question"].map(QUESTION_TO_AXIS)
    df["p_idx"] = df["Pain"].map(LEVEL_TO_IDX)
    df["o_idx"] = df["Obstruction"].map(LEVEL_TO_IDX)
    df["outcome"] = df["Outcome"].str.lower().map(OUTCOME_TO_CODE)
    for col, mapping in [("Pain", LEVEL_TO_IDX), ("Obstruction", LEVEL_TO_IDX), ("Question", QUESTION_TO_AXIS)]:
        assert df[col].isin(mapping).all(), f"unmapped values in {col}"
        assert df["outcome"].notna().all(), "unmapped outcome"
    df["outcome"] = df["outcome"].astype(int)
    df["action"] = (df["outcome"] != 3).astype(int)    # 0 = quit, 1 = compete


    # Flattened arrays for vectorized log-likelihood evaluation in JAX
    flat_q, flat_p, flat_o, flat_y, flat_a, flat_out = [], [], [], [], [], []
    for _, row in df.iterrows():
        y = np.asarray(row["ratings_norm"])
        flat_q.append(np.full(len(y), row["q_idx"], dtype=np.int32))
        flat_p.append(np.full(len(y), row["p_idx"], dtype=np.int32))
        flat_o.append(np.full(len(y), row["o_idx"], dtype=np.int32))
        flat_y.append(y)
        flat_a.append(np.full(len(y), row["action"], dtype=np.int32))
        flat_out.append(np.full(len(y), row["outcome"], dtype=np.int32))

    dataset = {
        "df": df,
        "q_idx": jnp.array(np.concatenate(flat_q)),
        "p_idx": jnp.array(np.concatenate(flat_p)),
        "o_idx": jnp.array(np.concatenate(flat_o)),
        "y": jnp.array(np.concatenate(flat_y)),
        "a_idx": jnp.array(np.concatenate(flat_a)),
        "outcome": jnp.array(np.concatenate(flat_out)),
    }
    return dataset

def split(ds, outcomes, traits=(0, 1, 2)):
    m = np.isin(np.asarray(ds["outcome"]), outcomes) & np.isin(np.asarray(ds["q_idx"]), traits)
    return {k: ds[k][m] for k in ["q_idx", "p_idx", "o_idx", "a_idx", "y"]}