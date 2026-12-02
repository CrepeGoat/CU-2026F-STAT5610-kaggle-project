import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle

COLORS = dict(
    sampled="darkgray",
    simulated="lightgray",
    empirical="darkorange",
    optimal="darkviolet",
    cross_validated="blue",
    true_good="green",
    true_bad="red",
)


def estimate_optimal_threshold(probs):
    # check that input is a pd.Series object
    _ = probs.index

    probs_count = len(probs)
    probs_sum = probs.sum()
    probs = probs.sort_values(ascending=False)

    probs_acc = 0

    def expr(i):
        return (probs_acc) / (probs_sum + i)

    i = 0
    for i in range(1, probs_count - 1):
        probs_acc += probs.iloc[i - 1]
        if expr(i) >= probs.iloc[i]:
            break
    else:
        i += 1

    result = (i, min(expr(i), probs.iloc[i - 1]))
    probs = probs.sort_index()

    return result


def make_predictions(probs, pp_count):
    result = probs.sort_values(ascending=False)
    result.iloc[0:pp_count] = 1
    result.iloc[pp_count:] = 0
    result = result.astype(np.int8).sort_index()
    return result


def test_estimate_optimal_threshold():
    probs = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    result = estimate_optimal_threshold(probs)
    print(result)


def plot_probs(probs, expt_prob, threshold, pos_pred_count):
    ax = sns.ecdfplot(probs, color=COLORS["sampled"])

    neg_pred_prop = 1 - (pos_pred_count / len(probs))

    # visualize threshold
    ax.vlines(
        threshold,
        0,
        min(neg_pred_prop + 0.05, 1),
        linestyles="-",
        colors=COLORS["optimal"],
    )

    # compare training response rate / max TP vs. prediction response rate / max TN
    ax.hlines(
        1 - expt_prob,
        0,
        1,
        colors=COLORS["empirical"],
        linestyle="-",
        linewidth=0.5,
        label="training response rate / max TP rate",
    )
    ax.add_patch(
        Rectangle(
            xy=(1, 1),
            width=1,
            height=expt_prob,
            angle=180,
            # facecolor=COLORS["empirical"],
            alpha=0.3,
            hatch="/",
            facecolor="none",
            hatchcolor=COLORS["empirical"],
            hatch_linewidth=0.5,
        )
    )

    ax.hlines(
        neg_pred_prop,
        0,
        1,
        linestyles="-",
        colors=COLORS["optimal"],
        linewidth=0.5,
        label='"optimal" threshold / max TN rate',
    )
    ax.add_patch(
        Rectangle(
            xy=(0, 0),
            width=1,
            height=neg_pred_prop,
            # facecolor=COLORS["empirical"],
            alpha=0.3,
            hatch="//",
            facecolor="none",
            hatchcolor=COLORS["optimal"],
            hatch_linewidth=0.5,
        )
    )

    # compare response rates - modeled test mean vs. training sample mean
    ax.vlines(
        expt_prob,
        0,
        1,
        colors=COLORS["empirical"],
        linestyle="-.",
        # linewidth=4,
        label="",
    )
    ax.vlines(
        np.mean(probs),
        0,
        1,
        colors=COLORS["sampled"],
        linestyle="--",
        # linewidth=2,
        label="mean modeled response rate",
    )

    ax.set_title("Estimated CDF of $\\Pr(Y = 1)$", loc="left")
    ax.set_xlabel("$\\Pr(Y = 1)$")
    ax.set_ylabel("")
    ax.set_xticks([0.25, 0.5, 0.75])
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")

    ax.set_box_aspect(1)
    # ax.axis("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()

    sns.despine(left=True, right=True, top=False, bottom=False)

    return ax


def calc_f_score(n, tp_count, tn_count):
    return (2 * tp_count) / (tp_count + n - tn_count)


def make_idx_folds(rng, n, fold_count):
    result = []
    indices = np.arange(n)
    rng.shuffle(indices)
    for f in range(fold_count):
        n_fold = len(indices) // (fold_count - f)
        result_i = np.zeros(n, dtype=np.bool)
        result_i[indices[:n_fold]] = True
        result.append(result_i)
        indices = indices[n_fold:]
    assert sum(np.count_nonzero(idx) for idx in result) == n
    return tuple(result)


def make_cvs(rng, df):
    return tuple(
        (df.iloc[np.logical_not(idx)], df.iloc[idx])
        for idx in make_idx_folds(rng, len(df.index), fold_count=5)
    )


def make_f_score_cvs(df, make_model_probs, make_model):
    result = []
    for df_cv_train, df_cv_test in make_cvs(np.random.default_rng(1), df):
        probs = make_model_probs(make_model(df_cv_train), df_cv_test.drop("Y", axis=1))
        pp_count, _ = estimate_optimal_threshold(probs)

        preds = make_predictions(probs, pp_count)
        response = df_cv_test.Y

        tp = np.count_nonzero(np.logical_and(preds == 1, response == 1))
        tn = np.count_nonzero(np.logical_and(preds == 0, response == 0))
        result.append(calc_f_score(n=len(response.index), tp_count=tp, tn_count=tn))

    return np.array(result)


def sample_probable_f_scores(rng, n, probs, pp_count, report_count):
    # check that input is a pd.Series object
    _ = probs.index

    probs = probs.sort_values(ascending=False)
    tp = np.zeros(n)
    tn = np.zeros(n)
    threshold_mask = np.zeros_like(probs, dtype=np.bool)
    threshold_mask[:pp_count] = True

    for i in range(n):
        report_mask = np.zeros_like(probs, dtype=np.bool)
        report_mask[:report_count] = True
        np.random.shuffle(report_mask)

        tp[i] = np.sum(
            rng.binomial(
                n=1,
                p=probs.iloc[np.logical_and(report_mask, threshold_mask)],
            )
        )
        tn[i] = np.sum(
            rng.binomial(
                n=1,
                p=1
                - probs.iloc[
                    np.logical_and(report_mask, np.logical_not(threshold_mask))
                ],
            )
        )

    probs = probs.sort_index()

    return calc_f_score(report_count, tp, tn)


def pos_in_sorted(a, x):
    return np.count_nonzero(x > a)


def plot_f_scores(*, cross_validated=None, empiricals, calculated, reported):
    if cross_validated is None:
        sim_right = 0.5
    else:
        sim_right = 0
    sim_left = -0.5
    sim_mid = (sim_right + sim_left) / 2

    ax = sns.violinplot(
        y=empiricals,
        inner=None,
        linewidth=0,
        color=COLORS["simulated"],
        label=f"simulated (n = {len(empiricals)})",
    )
    ax.hlines(
        np.quantile(empiricals, [0.025, 0.5, 0.975]),
        xmin=sim_left,
        xmax=sim_right,
        colors="white",
        linestyles="-",
        linewidth=0.75,
    )
    ax.add_artist(  # artist doesn't change the plot bounds
        Rectangle(
            xy=(0.5, 0),
            width=sim_right - 0.5,
            height=1,
            facecolor="white",
        )
    )

    def quantile_text(i, n):
        if i <= 0:
            return f"< ~{1 / n:.1%}"
        if i >= n:
            return f"> ~{1 - (1 / n):.1%}"
        else:
            return f"~{i / n:.1%}"

    ax.hlines(
        calculated,
        xmin=sim_left,
        xmax=sim_right,
        colors=COLORS["optimal"],
        linestyles="--",
        linewidth=1,
        label="theoretical optimal",
    )
    i_calc = pos_in_sorted(empiricals, calculated)
    ax.text(
        s=f"{calculated:.3f} ({quantile_text(i_calc, len(empiricals))})",
        x=sim_mid,
        horizontalalignment="right",
        y=calculated,
        verticalalignment="bottom",
        color=COLORS["optimal"],
    )
    if reported is not None:
        ax.hlines(
            reported,
            xmin=sim_left,
            xmax=sim_right,
            colors=COLORS["true_good"],
            linestyles="-",
            linewidth=1,
            label="actual (from Kaggle)",
        )
        i_rept = pos_in_sorted(empiricals, reported)
        ax.text(
            s=f"{reported:.3f} ({quantile_text(i_rept, len(empiricals))})",
            x=sim_mid,
            horizontalalignment="left",
            y=reported,
            verticalalignment="bottom",
            color=COLORS["true_good"],
        )

    if cross_validated is not None:
        cv_mean = np.mean(cross_validated)
        ax.hlines(
            cross_validated,
            xmin=sim_right,
            xmax=0.5,
            colors=COLORS["cross_validated"],
            linestyles="--",
            alpha=0.5,
            linewidth=0.75,
        )
        ax.hlines(
            cv_mean,
            xmin=sim_right,
            xmax=0.5,
            colors=COLORS["cross_validated"],
            linestyles="-",
            linewidth=1,
            label=f"CV (n-folds = {len(cross_validated)})",
        )
        ax.text(
            s=f"{cv_mean:.3f}",
            x=0.25,
            horizontalalignment="center",
            y=cv_mean,
            verticalalignment="bottom",
            color=COLORS["cross_validated"],
        )

    ax.set_title("Comparison of F-scores", loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.locator_params(axis="y", nbins=3)
    ax.set_xlim(-0.5, 0.5)
    ax.legend()

    sns.despine(left=True, right=True, top=False, bottom=False)

    return ax


if __name__ == "__main__":
    test_estimate_optimal_threshold()
