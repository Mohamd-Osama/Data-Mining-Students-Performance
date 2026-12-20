"""Streamlit UI for the Personalized Course Recommendation application.

The UI is a presentation layer on top of ``recommender.py``. Every course,
rule, similarity value and statistic comes from the real Coursera data in
``data/processed/`` produced by the notebooks in ``notebooks/``.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from recommender import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_RULE_WEIGHT,
    METHOD_CF,
    METHOD_HYBRID,
    METHOD_RULES,
    NOTEBOOK_MIN_CONFIDENCE,
    NOTEBOOK_MIN_LIFT,
    RecommendationResult,
    Recommender,
    StudentProfile,
    data_available,
    format_neighbors,
    is_safe_course_url,
    load_metadata,
    sanitize_keywords,
    sanitize_text,
)

st.set_page_config(
    page_title="Personalized Course Recommender",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROFILE_EXISTING = "Existing student (dataset)"
PROFILE_CUSTOM = "New / custom profile"

METHOD_LABELS: dict[str, str] = {
    "Association Rules (FP-Growth / Apriori)": METHOD_RULES,
    "Collaborative Filtering (item-item cosine)": METHOD_CF,
    "Hybrid (Rules + CF)": METHOD_HYBRID,
}

MASCOT_IMAGE_PATH = BASE_DIR / "assets" / "faroosa_mascot.jpg"

# Static, hardcoded bilingual mascot caption. No dynamic or user input is
# interpolated into this HTML snippet.
MASCOT_CAPTION_HTML = (
    '<div dir="rtl" lang="ar" style="direction: rtl; unicode-bidi: isolate; '
    "text-align: center; margin: 0.5rem 0 0.35rem; font-size: 0.9rem; "
    'line-height: 1.6; color: inherit; opacity: 0.92;">'
    "انا faroosa مذاكر Data Science عندكم ايه كورسات ؟"
    "</div>"
)

_MARKDOWN_SPECIAL = set("\\`*_{}[]()#+-!|>~")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading recommendation data...")
def get_recommender() -> Recommender:
    """Load the backend engine (similarity matrix, rules, reviewer index)."""
    return Recommender(DEFAULT_DATA_DIR)


@st.cache_data(show_spinner=False)
def cached_catalog() -> pd.DataFrame:
    """Load the course catalog dataset derived by the backend engine."""
    return get_recommender().catalog


@st.cache_data(show_spinner=False)
def cached_rules() -> pd.DataFrame:
    """Load the association rules table from the backend engine."""
    return get_recommender().rules_dataframe()


@st.cache_data(show_spinner=False)
def cached_metadata() -> dict[str, Any]:
    """Load build, coverage and evaluation metadata."""
    return load_metadata(DEFAULT_DATA_DIR)


@st.cache_data(show_spinner=False)
def cached_student_search(query: str, limit: int = 50) -> tuple[pd.DataFrame, int]:
    """Search reviewers in the backend index (cached per query)."""
    result = get_recommender().search_reviewers(query, limit=limit)
    return result.matches, result.total_matches


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def md_safe(value: Any) -> str:
    """Escape Markdown control characters in dynamic text (no HTML is used)."""
    text = sanitize_text(value, 400)
    return "".join("\\" + char if char in _MARKDOWN_SPECIAL else char for char in text)


def safe_url(value: Any) -> str | None:
    """Return the URL only when it points to the trusted Coursera domain."""
    return value if is_safe_course_url(value) else None


def join_courses(courses: Any, separator: str = " + ") -> str:
    """Join a tuple/list of course names, tolerating missing values."""
    if isinstance(courses, (tuple, list)):
        return separator.join(str(course) for course in courses)
    return ""


def link_column() -> Any:
    """Shared link column configuration for course tables."""
    return st.column_config.LinkColumn(
        "Coursera",
        display_text="Open",
        help="Opens the real course page from the Coursera catalog.",
    )


# ---------------------------------------------------------------------------
# Sidebar: mascot card, profile, optional filters and settings
# ---------------------------------------------------------------------------


def render_mascot_card() -> None:
    """Render the TA mascot photo card with a static bilingual caption."""
    if MASCOT_IMAGE_PATH.is_file():
        try:
            _, center, _ = st.columns([1, 6, 1])
            with center:
                st.image(str(MASCOT_IMAGE_PATH), width="stretch")
        except Exception:
            st.caption("Mascot image unavailable.")
    else:
        st.caption("Mascot image unavailable.")
    st.markdown(MASCOT_CAPTION_HTML, unsafe_allow_html=True)


def render_profile_summary(profile: StudentProfile) -> None:
    """Show compact metrics and the completed-course history of a student."""
    stats = profile.stats
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Courses", stats["n_courses"])
    col_b.metric("Avg rating", f"{stats['mean_rating']:.2f}")
    col_c.metric("Institutions", stats["n_institutions"])
    with st.expander(f"Completed courses ({stats['n_courses']})"):
        table = profile.items[["course_name", "institution", "rating"]].rename(
            columns={
                "course_name": "Course",
                "institution": "Institution",
                "rating": "Rating (1-5)",
            }
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            height=240,
            column_config={
                "Rating (1-5)": st.column_config.NumberColumn(format="%.2f")
            },
        )
        if stats.get("top_institutions"):
            top_text = ", ".join(
                f"{item['institution']} ({item['n_courses']})"
                for item in stats["top_institutions"]
            )
            st.caption("Top institutions: " + top_text)


def render_custom_profile_inputs(
    catalog_names: list[str],
) -> tuple[list[str], dict[str, float]]:
    """Inputs for a new/custom student profile (completed courses + ratings)."""
    completed = st.multiselect(
        "Completed courses",
        options=catalog_names,
        default=[],
        max_selections=25,
        key="custom_completed",
        placeholder="Search and select completed courses...",
        help="Already completed courses are always excluded from recommendations.",
    )
    ratings: dict[str, float] = {}
    if not completed:
        st.caption("No courses yet: cold-start popularity fallback will be shown.")
        return completed, ratings

    use_ratings = st.toggle(
        "Rate completed courses (1-5)",
        value=True,
        key="custom_use_ratings",
        help="Ratings are a grade proxy only; the dataset has no grades.",
    )
    if use_ratings:
        selection_hash = hashlib.md5("|".join(completed).encode("utf-8")).hexdigest()[:10]
        editor_input = pd.DataFrame(
            {"Course": completed, "Rating (1-5)": [4.0] * len(completed)}
        )
        edited = st.data_editor(
            editor_input,
            hide_index=True,
            disabled=["Course"],
            width="stretch",
            key=f"custom_ratings_{selection_hash}",
            column_config={
                "Course": st.column_config.TextColumn("Course", width="medium"),
                "Rating (1-5)": st.column_config.NumberColumn(
                    "Rating (1-5)",
                    min_value=1.0,
                    max_value=5.0,
                    step=0.5,
                    help="1 = poor experience, 5 = excellent (grade proxy).",
                ),
            },
        )
        for course_name, rating_value in zip(edited["Course"], edited["Rating (1-5)"]):
            if pd.notna(rating_value):
                ratings[str(course_name)] = float(
                    min(5.0, max(1.0, float(rating_value)))
                )
        st.caption("Default is 4.0; adjust to weight CF by your rating.")
    return completed, ratings


def render_profile_panel(
    recommender: Recommender, catalog_names: list[str]
) -> tuple[list[str], dict[str, float], StudentProfile | None]:
    """Render profile controls and return the resolved profile."""
    profile_mode = st.radio(
        "Profile source",
        [PROFILE_EXISTING, PROFILE_CUSTOM],
        key="profile_mode",
        help="Look up a dataset reviewer or build a new profile.",
    )
    if profile_mode == PROFILE_EXISTING:
        query = st.text_input(
            "Search student name",
            value="Muhammad A",
            max_chars=40,
            key="student_search",
            placeholder="e.g., Muhammad A",
            help="Case-insensitive substring search; most active matches first.",
        )
        matches, total_matches = cached_student_search(query, 50)
        if matches.empty:
            st.warning("No matching students. Try a shorter name or a custom profile.")
            return [], {}, None
        options = matches["reviewer"].astype(str).tolist()
        label_by_reviewer = {
            str(row.reviewer): (
                f"{row.reviewer} - {int(row.n_courses)} courses, "
                f"avg rating {float(row.avg_rating):.2f}"
            )
            for row in matches.itertuples(index=False)
        }
        if total_matches > len(options):
            st.caption(f"Top {len(options)} of {total_matches:,} matches. Refine to narrow.")
        selection_key = (
            "student_select_"
            + hashlib.md5(query.strip().casefold().encode("utf-8")).hexdigest()[:10]
        )
        selected = st.selectbox(
            "Select student",
            options=options,
            format_func=lambda name: label_by_reviewer.get(name, name),
            key=selection_key,
            help="Profiles are ordered by number of rated courses.",
        )
        try:
            profile = recommender.get_student_profile(selected)
        except ValueError:
            st.error("That student could not be loaded from the dataset.")
            return [], {}, None
        render_profile_summary(profile)
        return profile.completed, profile.ratings, profile

    completed, ratings = render_custom_profile_inputs(catalog_names)
    return completed, ratings, None


# ---------------------------------------------------------------------------
# Popularity fallback
# ---------------------------------------------------------------------------


def popular_with_fallback(
    recommender: Recommender,
    top_n: int,
    exclude: list[str],
    allowed: np.ndarray | None,
) -> tuple[pd.DataFrame, bool]:
    """Return popular courses, falling back to unfiltered when filters match none."""
    popular = recommender.popular_courses(top_n=top_n, exclude=exclude, allowed=allowed)
    if popular.empty and allowed is not None:
        popular = recommender.popular_courses(top_n=top_n, exclude=exclude, allowed=None)
        return popular, True
    return popular, False


def render_popularity_table(
    popular: pd.DataFrame, heading: str, download_key: str
) -> None:
    """Show dataset-wide popular courses as a clearly labelled fallback."""
    st.markdown(f"#### {heading}")
    display = pd.DataFrame(
        {
            "Rank": np.arange(1, len(popular) + 1),
            "Course": popular["course_name"].astype(str),
            "Institution": popular["institution"].astype(str),
            "Reviewers": popular["n_ratings"].astype(int),
            "Mean rating": popular["mean_rating"].round(2),
            "Coursera": [safe_url(url) for url in popular["course_url"]],
        }
    )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Reviewers": st.column_config.NumberColumn(format="%d"),
            "Mean rating": st.column_config.NumberColumn(format="%.2f"),
            "Coursera": link_column(),
        },
    )
    st.caption("Popularity fallback: ranked by reviewer count, then mean rating.")
    export = popular[
        [
            "course_id",
            "course_name",
            "institution",
            "n_ratings",
            "mean_rating",
            "support",
            "course_url",
        ]
    ].copy()
    export.insert(0, "rank", np.arange(1, len(export) + 1))
    st.download_button(
        "Download fallback list (CSV)",
        data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name="popular_courses_fallback.csv",
        mime="text/csv",
        key=download_key,
    )


# ---------------------------------------------------------------------------
# Recommendation rendering
# ---------------------------------------------------------------------------


def display_frame_for_result(
    result: RecommendationResult,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the compact presentation DataFrame and Streamlit column config."""
    items = result.items
    method = result.method
    meta = result.meta
    rank = np.arange(1, len(items) + 1)
    url_column = [safe_url(url) for url in items["course_url"]]

    if method == METHOD_RULES:
        display = pd.DataFrame(
            {
                "Rank": rank,
                "Course": items["course_name"].astype(str),
                "Institution": items["institution"].astype(str),
                "Rule strength": items["score"].round(3),
                "Confidence": items["confidence"].round(3),
                "Lift": items["lift"].round(2),
                "Support": items["support"].round(4),
                "Coursera": url_column,
            }
        )
        config = {
            "Rank": st.column_config.NumberColumn(width="small"),
            "Rule strength": st.column_config.NumberColumn(
                format="%.3f", help="confidence x lift of the best matching rule."
            ),
            "Confidence": st.column_config.NumberColumn(
                format="%.3f", help="P(consequent | antecedents) of the best rule."
            ),
            "Lift": st.column_config.NumberColumn(format="%.2f"),
            "Support": st.column_config.NumberColumn(format="%.4f"),
            "Coursera": link_column(),
        }
        return display, config

    if method == METHOD_CF:
        has_ratings = bool(meta.get("has_ratings"))
        score_label = "CF score (0-5)" if has_ratings else "CF score (0-1)"
        data: dict[str, Any] = {
            "Rank": rank,
            "Course": items["course_name"].astype(str),
            "Institution": items["institution"].astype(str),
            score_label: items["score"].round(4),
        }
        if has_ratings:
            data["Predicted rating"] = items["predicted_rating"].round(2)
        data["Mean similarity"] = items["mean_similarity"].round(4)
        data["Max similarity"] = items["max_similarity"].round(4)
        data["Coursera"] = url_column
        config: dict[str, Any] = {
            "Rank": st.column_config.NumberColumn(width="small"),
            "Mean similarity": st.column_config.NumberColumn(format="%.4f"),
            "Max similarity": st.column_config.NumberColumn(format="%.4f"),
            "Coursera": link_column(),
        }
        if has_ratings:
            config["Predicted rating"] = st.column_config.NumberColumn(
                format="%.2f",
                help="Sum of similarity x rating divided by sum of similarity.",
            )
            config[score_label] = st.column_config.NumberColumn(
                format="%.4f",
                help="Mean over completed courses of similarity x your rating (1-5).",
            )
        else:
            config[score_label] = st.column_config.NumberColumn(
                format="%.4f",
                help="Mean cosine similarity to your completed courses.",
            )
        return pd.DataFrame(data), config

    display = pd.DataFrame(
        {
            "Rank": rank,
            "Course": items["course_name"].astype(str),
            "Institution": items["institution"].astype(str),
            "Hybrid score": items["score"].round(3),
            "Rule part": items["rule_norm"].round(3),
            "CF part": items["cf_norm"].round(3),
            "Predicted rating": items["predicted_rating"].round(2),
            "Coursera": url_column,
        }
    )
    config = {
        "Rank": st.column_config.NumberColumn(width="small"),
        "Hybrid score": st.column_config.NumberColumn(
            format="%.3f",
            help="weight x normalized rule strength + (1 - weight) x normalized CF score.",
        ),
        "Rule part": st.column_config.NumberColumn(format="%.3f"),
        "CF part": st.column_config.NumberColumn(format="%.3f"),
        "Predicted rating": st.column_config.NumberColumn(format="%.2f"),
        "Coursera": link_column(),
    }
    return display, config


def export_frame_for_result(result: RecommendationResult) -> pd.DataFrame:
    """Flatten a result into a CSV-friendly export DataFrame."""
    items = result.items
    method = result.method
    meta = result.meta
    export = pd.DataFrame(
        {
            "rank": np.arange(1, len(items) + 1),
            "method": method,
            "course_name": items["course_name"].astype(str),
            "institution": items["institution"].astype(str),
            "course_url": items["course_url"].astype(str),
        }
    )
    if method == METHOD_RULES:
        export["rule_strength_conf_x_lift"] = items["score"].round(4)
        export["confidence"] = items["confidence"].round(4)
        export["lift"] = items["lift"].round(4)
        export["support"] = items["support"].round(6)
        export["antecedent_courses"] = [join_courses(a) for a in items["antecedent_courses"]]
        export["consequent_courses"] = [
            join_courses(c, ", ") for c in items["consequent_courses"]
        ]
        export["n_matching_rules"] = items["n_matching_rules"].astype(int)
        return export

    if method == METHOD_CF:
        export["cf_score"] = items["score"].round(6)
        export["mean_similarity"] = items["mean_similarity"].round(6)
        export["max_similarity"] = items["max_similarity"].round(6)
        export["predicted_rating"] = items["predicted_rating"].round(4)
        export["has_ratings"] = bool(meta.get("has_ratings"))
        export["top_contributing_courses"] = [
            format_neighbors(n) if isinstance(n, tuple) else ""
            for n in items["top_neighbors"]
        ]
        return export

    export["hybrid_score"] = items["score"].round(6)
    export["rule_norm"] = items["rule_norm"].round(6)
    export["cf_norm"] = items["cf_norm"].round(6)
    export["rule_score"] = items["rule_score"].round(6)
    export["cf_score"] = items["cf_score"].round(6)
    export["confidence"] = items["confidence"].round(4)
    export["lift"] = items["lift"].round(4)
    export["support"] = items["support"].round(6)
    export["predicted_rating"] = items["predicted_rating"].round(4)
    export["mean_similarity"] = items["mean_similarity"].round(6)
    export["antecedent_courses"] = [
        join_courses(a) if isinstance(a, tuple) else "" for a in items["antecedent_courses"]
    ]
    export["consequent_courses"] = [
        join_courses(c, ", ") if isinstance(c, tuple) else ""
        for c in items["consequent_courses"]
    ]
    export["top_contributing_courses"] = [
        format_neighbors(n) if isinstance(n, tuple) else ""
        for n in items["top_neighbors"]
    ]
    export["blend_mode"] = meta.get("blend_mode", "")
    return export


def render_rule_evidence(
    recommender: Recommender, rule_ids: Any, n_matching: Any
) -> None:
    """Render matched-rule evidence for one recommended course."""
    ids = list(rule_ids) if isinstance(rule_ids, tuple) else []
    rules = [recommender.get_rule(int(rule_id)) for rule_id in ids]
    rules = [rule for rule in rules if rule is not None]
    rules.sort(key=lambda rule: rule.strength, reverse=True)
    shown = rules[:5]
    count = int(n_matching) if n_matching is not None and pd.notna(n_matching) else len(rules)
    if not shown:
        return
    st.markdown(f"- **Association rules** - {count} matching rule(s), strongest first:")
    for rule in shown:
        st.markdown(
            f"  - If completed: **{md_safe(join_courses(rule.antecedents))}** -> "
            f"**{md_safe(join_courses(rule.consequents, ', '))}** - "
            f"support **{rule.support:.4f}**, confidence **{rule.confidence:.3f}**, "
            f"lift **{rule.lift:.2f}**, strength **{rule.strength:.2f}**"
        )
    if count > len(shown):
        st.caption(f"...and {count - len(shown)} more matching rule(s).")


def render_cf_evidence(
    row: pd.Series,
    meta: dict[str, Any],
    cf_score_value: float,
    normalized_value: float | None = None,
) -> None:
    """Render the collaborative-filtering explanation for one candidate."""
    has_ratings = bool(meta.get("has_ratings"))
    n_completed = int(meta.get("n_completed", 0))
    neighbors = row.get("top_neighbors")
    neighbors = neighbors if isinstance(neighbors, tuple) else ()
    suffix = (
        f" -> normalized CF part **{normalized_value:.3f}**"
        if normalized_value is not None
        else ""
    )
    if has_ratings:
        st.markdown(
            f"- **CF score:** mean over your {n_completed} completed courses of "
            f"similarity x your rating = **{cf_score_value:.4f}** (range 0-5){suffix}."
        )
        predicted = row.get("predicted_rating")
        if predicted is not None and pd.notna(predicted):
            st.markdown(
                f"- **Predicted rating:** **{float(predicted):.2f} / 5** "
                "(weighted average by similarity)."
            )
    else:
        st.markdown(
            f"- **CF score (mean similarity, range 0-1):** **{cf_score_value:.4f}** "
            f"averaged over {n_completed} completed course(s){suffix}."
        )
    if neighbors:
        st.markdown("- **Top contributing completed courses:**")
        for neighbor in neighbors:
            line = (
                f"  - {md_safe(neighbor['course_name'])} - similarity "
                f"**{neighbor['similarity']:.3f}**"
            )
            if neighbor.get("rating") is not None:
                line += f", your rating **{neighbor['rating']:.2f}**"
            line += f", contribution **{neighbor['contribution']:.4f}**"
            st.markdown(line)
    else:
        st.caption("No completed course has a positive similarity with this candidate.")


def render_recommendation_result(
    recommender: Recommender, result: RecommendationResult
) -> None:
    """Render the ranked table, CSV export and per-course explanations."""
    items = result.items
    meta = result.meta
    method = result.method
    count = len(items)
    st.subheader(f"Top {count} recommendation{'s' if count != 1 else ''}")

    if method == METHOD_RULES:
        st.caption(
            f"Association Rules - {meta.get('rules_fired_total', 0)} rules fired, "
            f"{meta.get('rules_passing_threshold', 0)} pass thresholds, "
            f"{meta.get('n_rule_candidates', 0)} candidate course(s)."
        )
    elif method == METHOD_CF:
        scoring = (
            "rating-weighted similarity" if meta.get("has_ratings") else "mean cosine similarity"
        )
        st.caption(
            f"Collaborative Filtering - {meta.get('n_cf_candidates', 0)} candidate course(s) "
            f"ranked by {scoring}."
        )
    else:
        weight = float(meta.get("rule_weight", DEFAULT_RULE_WEIGHT))
        mode = meta.get("blend_mode")
        if mode == "blended":
            detail = f"rule weight {weight:.2f}"
        elif mode == "rules_only_weight_renormalized":
            detail = "no CF candidates; rules-only fallback"
        else:
            detail = "no rule candidates; CF-only fallback"
        st.caption(
            f"Hybrid - {meta.get('n_rule_candidates', 0)} rule candidate(s), "
            f"{meta.get('n_cf_candidates', 0)} CF candidate(s), {detail}."
        )

    display, config = display_frame_for_result(result)
    st.dataframe(display, hide_index=True, width="stretch", column_config=config)

    export = export_frame_for_result(result)
    st.download_button(
        "Download recommendations (CSV)",
        data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"recommendations_{method}.csv",
        mime="text/csv",
        key=f"download_recommendations_{method}",
    )

    st.markdown("#### Why these courses?")
    for position, (_, row) in enumerate(items.iterrows(), start=1):
        label = f"{position}. {md_safe(row['course_name'])} - {md_safe(row['institution'])}"
        with st.expander(label):
            details = recommender.get_course(row["course_name"])
            st.markdown(
                f"**Institution:** {md_safe(details['institution'])} | "
                f"**Mean rating:** {details['mean_rating']:.2f} / 5 from "
                f"{details['n_ratings']:,} reviewers | **Share of reviewers:** "
                f"{details['support']:.2%}"
            )
            if method == METHOD_RULES:
                render_rule_evidence(
                    recommender, row.get("matched_rule_ids"), row.get("n_matching_rules")
                )
            elif method == METHOD_CF:
                render_cf_evidence(row, meta, float(row["score"]))
            else:
                antecedents = row.get("antecedent_courses")
                if isinstance(antecedents, tuple):
                    render_rule_evidence(
                        recommender, row.get("matched_rule_ids"), row.get("n_matching_rules")
                    )
                    st.markdown(
                        f"  - Raw rule strength: **{float(row['rule_score']):.3f}** -> "
                        f"normalized rule part **{float(row['rule_norm']):.3f}**."
                    )
                cf_score = row.get("cf_score")
                if cf_score is not None and pd.notna(cf_score):
                    render_cf_evidence(
                        row, meta, float(cf_score), float(row.get("cf_norm", 0.0))
                    )
                weight = float(meta.get("rule_weight", DEFAULT_RULE_WEIGHT))
                mode = meta.get("blend_mode")
                if mode == "blended":
                    st.markdown(
                        f"- **Hybrid blend:** {weight:.2f} x {float(row['rule_norm']):.3f} + "
                        f"{1.0 - weight:.2f} x {float(row['cf_norm']):.3f} = "
                        f"**{float(row['score']):.3f}**"
                    )
                elif mode == "rules_only_weight_renormalized":
                    st.markdown(
                        "- **Hybrid blend:** no CF candidate, so the rule part is used directly "
                        f"(**{float(row['rule_norm']):.3f}**)."
                    )
                else:
                    st.markdown(
                        "- **Hybrid blend:** no rule candidate, so the CF part is used directly "
                        f"(**{float(row['cf_norm']):.3f}**)."
                    )
            url = safe_url(details["course_url"])
            if url:
                st.link_button("Open course on Coursera", url)


def empty_reason_message(
    result: RecommendationResult, min_confidence: float, min_lift: float
) -> str:
    """Human-readable explanation for an empty recommendation result."""
    meta = result.meta
    reason = meta.get("empty_reason")
    if result.method == METHOD_RULES:
        if reason == "no_rule_fired":
            return (
                "No association rule fires for this profile. Try adding completed courses or "
                "switch to Collaborative Filtering or Hybrid."
            )
        if reason == "no_rule_passed_thresholds":
            return (
                f"{meta.get('rules_fired_total', 0)} rule(s) fired, but none pass the current "
                f"thresholds (confidence >= {min_confidence:.2f}, lift > {min_lift:.2f})."
            )
        return (
            f"{meta.get('rules_fired_total', 0)} rule(s) fired, but every suggested course is "
            "already completed or outside your filters."
        )
    if result.method == METHOD_CF:
        return "No non-completed course shares a positive similarity signal with this profile."
    return (
        "Neither association rules nor collaborative filtering produced a candidate for this "
        "profile. Try other courses, thresholds or methods."
    )


# ---------------------------------------------------------------------------
# Learning path rendering
# ---------------------------------------------------------------------------


def render_path_table(steps: pd.DataFrame) -> None:
    """Render rule-chain steps as a table with the supporting rule for each step."""
    rows = []
    for _, step in steps.iterrows():
        antecedents = join_courses(step["antecedent_courses"])
        consequents = join_courses(step["consequent_courses"], ", ")
        rows.append(
            {
                "Step": int(step["step"]),
                "Course": str(step["course_name"]),
                "Institution": str(step["institution"]),
                "Supporting rule": f"If completed: {antecedents} -> {consequents}",
                "Confidence": round(float(step["confidence"]), 3),
                "Lift": round(float(step["lift"]), 2),
                "Strength": round(float(step["score"]), 2),
                "Coursera": safe_url(step["course_url"]),
            }
        )
    display = pd.DataFrame(rows)
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Step": st.column_config.NumberColumn(width="small"),
            "Confidence": st.column_config.NumberColumn(format="%.3f"),
            "Lift": st.column_config.NumberColumn(format="%.2f"),
            "Strength": st.column_config.NumberColumn(
                format="%.2f", help="confidence x lift of the rule for this step."
            ),
            "Coursera": link_column(),
        },
    )


def render_starter_table(popular: pd.DataFrame) -> None:
    """Show a popularity-ordered starter sequence for cold-start profiles."""
    display = pd.DataFrame(
        {
            "Step": np.arange(1, len(popular) + 1),
            "Course": popular["course_name"].astype(str),
            "Institution": popular["institution"].astype(str),
            "Reviewers": popular["n_ratings"].astype(int),
            "Mean rating": popular["mean_rating"].round(2),
            "Coursera": [safe_url(url) for url in popular["course_url"]],
        }
    )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Step": st.column_config.NumberColumn(width="small"),
            "Reviewers": st.column_config.NumberColumn(format="%d"),
            "Mean rating": st.column_config.NumberColumn(format="%.2f"),
            "Coursera": link_column(),
        },
    )


def path_stopped_message(reason: str, min_confidence: float, min_lift: float) -> str:
    """Explain why a rule chain could not start or continue."""
    if reason == "no_rule_fired":
        return (
            "No rule chain can start: no rule has all antecedents covered by these completed "
            "courses. Try CF or add courses that appear as rule antecedents."
        )
    if reason == "no_rule_passed_thresholds":
        return (
            f"Rules fire, but none pass the current thresholds (confidence >= "
            f"{min_confidence:.2f}, lift > {min_lift:.2f}). Lower them or reset defaults."
        )
    if reason == "no_new_course_available":
        return "Rules fire, but every suggested course is already completed or filtered out."
    if reason == "no_completed_courses":
        return "Cold start: no completed courses, so no rule chain can start."
    return "No further rule fires from the extended profile."


# ---------------------------------------------------------------------------
# Insights tab
# ---------------------------------------------------------------------------


def render_insights_tab(
    recommender: Recommender,
    rules_frame: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """Render dataset and model insights computed from the real data files."""
    dataset = metadata.get("dataset", {})
    mining = metadata.get("mining", {})
    cf_meta = metadata.get("cf", {})
    diagnostics = metadata.get("notebook_diagnostics", {})
    verification = metadata.get("mining_verification")
    evaluation = metadata.get("evaluation")

    st.subheader("Dataset & model insights")
    metrics = st.columns(6)
    metrics[0].metric("Interactions", f"{int(dataset.get('interactions_used', 0)):,}")
    metrics[1].metric("Reviewers", f"{int(dataset.get('n_reviewers', 0)):,}")
    metrics[2].metric("Courses", f"{int(dataset.get('n_courses', 0)):,}")
    metrics[3].metric("Institutions", f"{int(dataset.get('n_institutions', 0)):,}")
    metrics[4].metric(
        "Frequent itemsets", f"{diagnostics.get('frequent_itemsets_fp_growth', '-')}"
    )
    metrics[5].metric("Strong rules", f"{mining.get('n_rules', 0)}")
    st.caption(
        "Computed from data/processed and saved notebook outputs. "
        f"Metadata generated {metadata.get('generated_at_utc', '-')}."
    )

    with st.expander("Dataset & profile dimensions", expanded=False):
        st.markdown(
            f"- **Raw data:** `Coursera_courses.csv` ({int(dataset.get('raw_courses_rows', 0))} "
            f"courses) and `Coursera_reviews.csv` ({int(dataset.get('raw_reviews_rows', 0)):,} "
            "reviews).\n"
            f"- **Cleaned:** {int(dataset.get('cleaned_rows_total', 0)):,} rows; "
            f"{int(dataset.get('cleaned_rows_missing_reviewer', 0))} missing-reviewer rows are "
            "excluded by the notebook crosstab/pivot.\n"
            f"- **Used:** {int(dataset.get('interactions_used', 0)):,} interactions, "
            f"{int(dataset.get('n_reviewers', 0)):,} reviewers, "
            f"{int(dataset.get('n_courses', 0))} courses "
            f"({int(dataset.get('n_institutions', 0))} institutions).\n"
            f"- **Ratings:** mean {float(dataset.get('mean_rating', 0.0)):.2f}; "
            f"{float(dataset.get('five_star_share', 0.0)):.1%} are 5-star. "
            f"{float(dataset.get('share_reviewers_with_ge2', 0.0)):.1%} of reviewers rated "
            f">= 2 courses, {float(dataset.get('share_reviewers_with_ge3', 0.0)):.1%} >= 3, "
            f"{float(dataset.get('share_reviewers_with_ge5', 0.0)):.1%} >= 5."
        )
        dimensions = dataset.get("profile_dimensions", {})
        mapping = pd.DataFrame(
            {
                "Profile dimension": [
                    "Completed courses",
                    "Previous grades",
                    "Interests",
                    "Learning behavior",
                ],
                "Status in dataset": [
                    "Available (reviewer x course interactions)",
                    "NOT in dataset (no grade/GPA/exam fields)",
                    "NOT an explicit field",
                    "NOT an explicit field",
                ],
                "How the app handles it": [
                    "Existing-student lookup; custom multiselect; completed courses are always "
                    "excluded from recommendations.",
                    dimensions.get(
                        "previous_grades",
                        "Reviewer ratings (1-5) are the only prior-performance proxy and are "
                        "labelled as such.",
                    ),
                    dimensions.get(
                        "interests",
                        "Optional keywords match real course titles literally; optional "
                        "institution filter uses the real institution column.",
                    ),
                    dimensions.get(
                        "learning_behavior",
                        "Only interaction-history proxies: courses rated, mean rating given, "
                        "institutions studied.",
                    ),
                ],
            }
        )
        st.dataframe(mapping, hide_index=True, width="stretch")

    with st.expander(f"Association rules ({int(mining.get('n_rules', 0))} rules)", expanded=False):
        shape = mining.get("transaction_matrix_shape", [0, 0])
        decoding = mining.get("rule_side_decoding", {})
        st.markdown(
            f"- **Transaction matrix:** {int(shape[0]):,} reviewers x {int(shape[1])} courses, "
            "binary (1 = rated).\n"
            f"- **Mining (`min_support = 0.002`):** FP-Growth found "
            f"**{diagnostics.get('frequent_itemsets_fp_growth', '-')}** itemsets in "
            f"{diagnostics.get('fp_growth_execution_time_sec', '-')} s; Apriori found "
            f"**{diagnostics.get('frequent_itemsets_apriori', '-')}** in "
            f"{diagnostics.get('apriori_execution_time_sec', '-')} s.\n"
            f"- **Rules:** confidence >= 0.20 and lift > 1.0 -> "
            f"**{mining.get('n_rules', 0)} rules** covering "
            f"{mining.get('n_courses_in_rules', 0)} courses. Lift "
            f"{float(mining.get('lift_min', 0.0)):.2f}-{float(mining.get('lift_max', 0.0)):.2f}; "
            f"confidence {float(mining.get('confidence_min', 0.0)):.3f}-"
            f"{float(mining.get('confidence_max', 0.0)):.3f}.\n"
            f"- **Decoding:** 37 course titles contain commas, so each side was uniquely "
            "decoded against the course vocabulary "
            f"({decoding.get('sides_uniquely_decoded', 0)}/{decoding.get('sides_checked', 0)} "
            f"sides, {decoding.get('total_course_tokens', 0)} tokens)."
        )
        if verification:
            st.markdown(
                f"- **Reproduction check:** FP-Growth and Apriori both produced "
                f"**{verification.get('frequent_itemsets_fp_growth')}** identical itemsets; the "
                f"{verification.get('rules_after_lift_filter')} reproduced rules match the saved "
                f"rules as a set (verified {verification.get('verified_at_utc', '')})."
            )
        coverage = mining.get("coverage", {})
        if coverage:
            st.markdown(
                f"- **Coverage:** {float(coverage.get('share_with_any_fired_rule', 0.0)):.1%} of "
                "reviewers satisfy at least one rule's antecedents; "
                f"{float(coverage.get('share_with_new_recommendation', 0.0)):.1%} receive at "
                "least one new course."
            )
        show_all = st.toggle(
            f"Show all {len(rules_frame)} rules (otherwise top 15 by lift)",
            value=False,
            key="show_all_rules",
        )
        rules_sorted = rules_frame.sort_values(
            ["lift", "confidence"], ascending=[False, False]
        ).head(len(rules_frame) if show_all else 15)
        rules_display = pd.DataFrame(
            {
                "Rule": rules_sorted["rule_id"].astype(int),
                "If completed": rules_sorted["antecedents"].astype(str),
                "Then": rules_sorted["consequents"].astype(str),
                "Support": rules_sorted["support"].round(5),
                "Confidence": rules_sorted["confidence"].round(3),
                "Lift": rules_sorted["lift"].round(2),
                "Strength": rules_sorted["strength"].round(2),
            }
        )
        st.dataframe(
            rules_display,
            hide_index=True,
            width="stretch",
            column_config={
                "Rule": st.column_config.NumberColumn(width="small"),
                "Support": st.column_config.NumberColumn(format="%.5f"),
                "Confidence": st.column_config.NumberColumn(format="%.3f"),
                "Lift": st.column_config.NumberColumn(format="%.2f"),
                "Strength": st.column_config.NumberColumn(
                    "Strength", format="%.2f", help="confidence x lift."
                ),
            },
        )
        st.caption(
            "If completed lists all required antecedents; Then lists consequents. "
            "Strength = confidence x lift."
        )

    with st.expander("Collaborative filtering", expanded=False):
        cf_shape = cf_meta.get("ratings_matrix_shape", [0, 0])
        st.markdown(
            f"- **Ratings matrix:** {int(cf_shape[0]):,} reviewers x {int(cf_shape[1])} courses, "
            f"float32, unrated = {cf_meta.get('unrated_value', 0)}.\n"
            "- **Similarity:** item-item cosine over raw rating vectors; diagonal 1.0; saved "
            "rounded to 6 decimals.\n"
            f"- **Off-diagonal:** mean {float(cf_meta.get('offdiag_mean', 0.0)):.4f}, median "
            f"{float(cf_meta.get('offdiag_median', 0.0)):.4f}, max "
            f"{float(cf_meta.get('offdiag_max', 0.0)):.4f}; "
            f"{float(cf_meta.get('positive_pairs_share', 0.0)):.1%} of pairs are non-zero.\n"
            "- **Scoring:** mean over completed courses of similarity x rating (1-5, or 1.0 "
            "when unrated); predicted rating = sum(similarity x rating) / sum(similarity)."
        )
        top_pairs = pd.DataFrame(cf_meta.get("top_similar_pairs", []))
        if not top_pairs.empty:
            st.markdown("##### Most similar course pairs")
            pairs_display = pd.DataFrame(
                {
                    "Rank": np.arange(1, len(top_pairs) + 1),
                    "Course A": top_pairs["course_a"].astype(str),
                    "Course B": top_pairs["course_b"].astype(str),
                    "Cosine similarity": top_pairs["similarity"].round(4),
                }
            )
            st.dataframe(
                pairs_display,
                hide_index=True,
                width="stretch",
                column_config={
                    "Rank": st.column_config.NumberColumn(width="small"),
                    "Cosine similarity": st.column_config.NumberColumn(format="%.4f"),
                },
            )

    with st.expander("Offline evaluation & diagnostics", expanded=False):
        if evaluation:
            thresholds = evaluation.get("rule_thresholds", {})
            st.markdown(
                f"**Holdout protocol:** {evaluation.get('protocol', '')} "
                f"Sample: **{int(evaluation.get('sample_size', 0)):,}** reviewers (of "
                f"{int(evaluation.get('eligible_reviewers_with_ge3_courses', 0)):,} with >= 3 "
                f"courses), seed {evaluation.get('seed')}, hybrid rule weight "
                f"{evaluation.get('hybrid_rule_weight')}, thresholds confidence >= "
                f"{thresholds.get('min_confidence')} and lift > {thresholds.get('min_lift')}."
            )
            labels = {
                "cf": "Collaborative Filtering",
                "rules": "Association Rules",
                "hybrid": "Hybrid (rule weight 0.5)",
                "popularity": "Popularity baseline",
            }
            eval_rows = []
            for key, values in evaluation.get("methods", {}).items():
                eval_rows.append(
                    {
                        "Method": labels.get(key, key),
                        "HitRate@5": round(float(values.get("hit_rate_at_5", 0.0)), 4),
                        "HitRate@10": round(float(values.get("hit_rate_at_10", 0.0)), 4),
                        "NDCG@10": round(float(values.get("ndcg_at_10", 0.0)), 4),
                        "MRR@10": round(float(values.get("mrr_at_10", 0.0)), 4),
                        "Coverage": round(float(values.get("has_recommendation", 0.0)), 4),
                    }
                )
            st.dataframe(
                pd.DataFrame(eval_rows),
                hide_index=True,
                width="stretch",
                column_config={
                    column: st.column_config.NumberColumn(format="%.4f")
                    for column in ["HitRate@5", "HitRate@10", "NDCG@10", "MRR@10", "Coverage"]
                },
            )
            st.caption(evaluation.get("note", ""))
        else:
            st.info("No holdout evaluation is stored in `data/processed/metadata.json`.")
        st.markdown(
            f"**Notebook diagnostics:** FP-Growth "
            f"{diagnostics.get('frequent_itemsets_fp_growth')} itemsets in "
            f"{diagnostics.get('fp_growth_execution_time_sec')} s; Apriori "
            f"{diagnostics.get('frequent_itemsets_apriori')} itemsets in "
            f"{diagnostics.get('apriori_execution_time_sec')} s; "
            f"{diagnostics.get('strong_rules')} strong rules after confidence >= 0.2 and "
            "lift > 1.0. The notebooks contain no offline evaluation metrics; the holdout "
            "table was precomputed with the same backend functions and stored in "
            "`data/processed/metadata.json`."
        )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point: build the sidebar, compute recommendations and render tabs."""
    if not data_available(DEFAULT_DATA_DIR):
        st.error(
            "Required processed data files were not found in the `data/processed/` folder. "
            "Make sure the notebook outputs and `metadata.json` are present, then reload."
        )
        st.stop()

    try:
        recommender = get_recommender()
        catalog = cached_catalog()
        rules_frame = cached_rules()
        metadata = cached_metadata()
    except Exception:
        st.error(
            "The processed data files could not be loaded. Check `data/processed/` and "
            "reload the page."
        )
        st.stop()

    catalog_names = catalog["course_name"].astype(str).tolist()

    # --- Sidebar: mascot card, profile, collapsed filters & settings ----
    with st.sidebar:
        render_mascot_card()
        completed, ratings, profile = render_profile_panel(recommender, catalog_names)
        del profile  # Profile details are already rendered; only the lists are needed below.

        with st.expander("Optional filters", expanded=False):
            keyword_text = st.text_input(
                "Interest keywords",
                value="",
                max_chars=200,
                key="interest_keywords",
                placeholder="e.g., python, data science, excel",
                help="Literal case-insensitive title match; interests are not a dataset field.",
            )
            keywords = sanitize_keywords(keyword_text)
            if keyword_text.strip() and not keywords:
                st.caption("No usable keywords entered.")
            institution_options = sorted(catalog["institution"].astype(str).unique().tolist())
            institution_selection = st.multiselect(
                "Preferred institutions",
                options=institution_options,
                default=[],
                key="institution_filter",
                placeholder="Any institution",
                help="Restrict candidates to selected real institutions.",
            )
            allowed = recommender.allowed_mask(
                keywords=keywords, institutions=institution_selection
            )
            if allowed is not None:
                st.caption(f"{int(allowed.sum())} course(s) match your filters.")

        with st.expander("Recommendation settings", expanded=False):
            method_label = st.selectbox(
                "Method",
                options=list(METHOD_LABELS.keys()),
                key="method_label",
                help="Rules = mined FP-Growth rules; CF = item-based cosine similarity.",
            )
            method = METHOD_LABELS[method_label]
            top_n = st.slider(
                "Number of recommendations",
                min_value=3,
                max_value=20,
                value=8,
                step=1,
                key="top_n",
            )
            min_confidence = NOTEBOOK_MIN_CONFIDENCE
            min_lift = NOTEBOOK_MIN_LIFT
            rule_weight = DEFAULT_RULE_WEIGHT
            if method in (METHOD_RULES, METHOD_HYBRID):
                min_confidence = st.slider(
                    "Minimum confidence",
                    min_value=0.20,
                    max_value=0.80,
                    value=0.20,
                    step=0.05,
                    key="min_confidence",
                    help="Notebook rule filter: confidence >= 0.20.",
                )
                min_lift = st.slider(
                    "Minimum lift (strictly greater)",
                    min_value=1.0,
                    max_value=55.0,
                    value=1.0,
                    step=0.5,
                    key="min_lift",
                    help="Notebook rule filter: lift > 1.0 (saved rules range 5.11-52.03).",
                )
            if method == METHOD_HYBRID:
                rule_weight = st.slider(
                    "Rule weight in hybrid blend",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.05,
                    key="rule_weight",
                    help="Hybrid = weight x normalized rule strength + (1 - weight) x CF.",
                )

    # --- Compute recommendations once per rerun -------------------------
    recommendation: RecommendationResult | None = None
    recommendation_error: str | None = None
    filters_stripped = False
    if completed:
        try:
            recommendation = recommender.recommend(
                method,
                completed,
                ratings if ratings else None,
                top_n=top_n,
                allowed=allowed,
                min_confidence=min_confidence,
                min_lift=min_lift,
                rule_weight=rule_weight,
            )
            if recommendation.is_empty and allowed is not None:
                unfiltered = recommender.recommend(
                    method,
                    completed,
                    ratings if ratings else None,
                    top_n=top_n,
                    allowed=None,
                    min_confidence=min_confidence,
                    min_lift=min_lift,
                    rule_weight=rule_weight,
                )
                filters_stripped = not unfiltered.is_empty
                recommendation = unfiltered
        except ValueError as exc:
            recommendation_error = f"Invalid profile input: {exc}"
        except Exception:
            recommendation_error = (
                "Recommendations could not be computed for this profile. "
                "Try different settings or reload the page."
            )

    # --- Header ----------------------------------------------------------
    st.title("Personalized Course Recommendation")
    st.caption(
        "Association rules and item-based collaborative filtering on real Coursera data."
    )

    tab_recommendations, tab_learning_path, tab_explorer, tab_insights = st.tabs(
        ["Recommendations", "Learning path", "Course explorer", "Dataset & model insights"]
    )

    # --- Tab 1: Recommendations -----------------------------------------
    with tab_recommendations:
        if recommendation_error:
            st.error(recommendation_error)
        elif not completed:
            popular, filters_removed = popular_with_fallback(
                recommender, top_n=top_n, exclude=[], allowed=allowed
            )
            if popular.empty:
                st.info("No courses are available to display.")
            else:
                if filters_removed:
                    notice = (
                        "Cold start: no completed courses yet, and your filters matched "
                        "nothing - showing dataset-wide popular courses."
                    )
                elif allowed is not None:
                    notice = (
                        "Cold start: no completed courses yet - showing popular courses "
                        "matching your filters."
                    )
                else:
                    notice = "Cold start: no completed courses yet - showing popular courses."
                st.info(notice)
                render_popularity_table(
                    popular, "Starter courses (popularity fallback)", "download_popularity"
                )
        elif recommendation is None:
            st.warning("No recommendations are available for the current profile.")
        elif recommendation.is_empty:
            message = empty_reason_message(recommendation, min_confidence, min_lift)
            popular, filters_removed = popular_with_fallback(
                recommender, top_n=top_n, exclude=completed, allowed=allowed
            )
            if popular.empty:
                st.warning(message)
            else:
                if filters_removed:
                    fallback = (
                        "Your filters matched no fallback courses, so dataset-wide popular "
                        "courses are shown instead."
                    )
                else:
                    fallback = "Popular courses are shown instead."
                st.warning(f"{message} {fallback}")
                render_popularity_table(
                    popular, "Fallback: popular courses", "download_popularity"
                )
        else:
            if filters_stripped:
                st.info(
                    "Filters hid every candidate - showing recommendations without filters."
                )
            render_recommendation_result(recommender, recommendation)

    # --- Tab 2: Learning path -------------------------------------------
    with tab_learning_path:
        st.subheader("Learning path")
        st.caption(
            "Rule-chained next steps (max 5): each step extends your profile and re-runs the rules."
        )
        with st.expander("How this path is built", expanded=False):
            st.markdown(
                "The dataset has no prerequisite, difficulty or duration columns. The sequence "
                "is derived from association-rule chains only: each step is the strongest "
                "rule-supported next course for your completed courses plus earlier steps. "
                "It is not a prerequisite chain."
            )
        if not completed:
            popular, filters_removed = popular_with_fallback(
                recommender, top_n=5, exclude=[], allowed=allowed
            )
            if popular.empty:
                st.info("No starter courses are available to display.")
            else:
                if filters_removed:
                    notice = (
                        "Cold start: no completed courses, and your filters matched nothing - "
                        "showing dataset-wide starter courses."
                    )
                elif allowed is not None:
                    notice = (
                        "Cold start: no completed courses - showing popular starter courses "
                        "matching your filters."
                    )
                else:
                    notice = (
                        "Cold start: no completed courses - showing a popular starter sequence."
                    )
                st.info(notice)
                render_starter_table(popular)
        else:
            try:
                path = recommender.build_rule_path(
                    completed,
                    ratings=ratings if ratings else None,
                    max_steps=5,
                    allowed=allowed,
                    min_confidence=min_confidence,
                    min_lift=min_lift,
                )
                path_filters_stripped = False
                if path.is_empty and allowed is not None:
                    unfiltered_path = recommender.build_rule_path(
                        completed,
                        ratings=ratings if ratings else None,
                        max_steps=5,
                        allowed=None,
                        min_confidence=min_confidence,
                        min_lift=min_lift,
                    )
                    path_filters_stripped = not unfiltered_path.is_empty
                    path = unfiltered_path
                if path_filters_stripped:
                    st.info("Filters hid every rule-chain step - showing the chain without filters.")
                if path.is_empty:
                    st.info(
                        path_stopped_message(
                            str(path.meta.get("stopped_reason", "")),
                            min_confidence,
                            min_lift,
                        )
                    )
                else:
                    render_path_table(path.steps)
                    if path.meta.get("stopped_reason") == "max_steps_reached":
                        st.caption("Chain stopped at the 5-step limit.")
                    else:
                        st.caption("Chain stopped: no further rule fires from the extended profile.")
            except ValueError as exc:
                st.error(f"Invalid profile input: {exc}")
            except Exception:
                st.error("The learning path could not be computed for this profile.")

        st.divider()
        with st.expander("Ranked next steps under the selected method", expanded=False):
            if not completed:
                st.caption(
                    "Cold start: see the popularity-ordered starter sequence above. It is not "
                    "personalized and not a prerequisite chain."
                )
            elif recommendation is not None and not recommendation.is_empty:
                st.caption(f"Order from: {method_label}.")
                step_items = recommendation.items
                if method == METHOD_RULES:
                    score_column = "Rule strength"
                    score_values = step_items["score"].round(3)
                elif method == METHOD_CF:
                    score_column = (
                        "CF score (0-5)"
                        if recommendation.meta.get("has_ratings")
                        else "CF score (0-1)"
                    )
                    score_values = step_items["score"].round(4)
                else:
                    score_column = "Hybrid score"
                    score_values = step_items["score"].round(3)
                sequence = pd.DataFrame(
                    {
                        "Step": np.arange(1, len(step_items) + 1),
                        "Course": step_items["course_name"].astype(str),
                        "Institution": step_items["institution"].astype(str),
                        score_column: score_values,
                        "Coursera": [safe_url(url) for url in step_items["course_url"]],
                    }
                )
                st.dataframe(
                    sequence,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Step": st.column_config.NumberColumn(width="small"),
                        score_column: st.column_config.NumberColumn(
                            format="%.4f" if method == METHOD_CF else "%.3f"
                        ),
                        "Coursera": link_column(),
                    },
                )
            else:
                st.info(
                    "No method-ranked steps are available; see the Recommendations tab."
                )

    # --- Tab 3: Course explorer -----------------------------------------
    with tab_explorer:
        st.subheader("Course explorer")
        st.caption(
            "Inspect dataset statistics, similar courses and association rules for any course."
        )
        default_course = (
            "Machine Learning" if "Machine Learning" in catalog_names else catalog_names[0]
        )
        selected_course = st.selectbox(
            "Choose a course",
            options=catalog_names,
            index=catalog_names.index(default_course),
            key="explorer_course",
        )
        details = recommender.get_course(selected_course)
        st.markdown(f"**{md_safe(details['course_name'])}** - {md_safe(details['institution'])}")
        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("Reviewers", f"{details['n_ratings']:,}")
        metric_b.metric("Mean rating", f"{details['mean_rating']:.2f} / 5")
        metric_c.metric("Share of reviewers", f"{details['support']:.2%}")
        url = safe_url(details["course_url"])
        if url:
            st.link_button("Open course on Coursera", url)

        left, right = st.columns([1, 1.4])
        with left:
            st.markdown("##### Most similar courses")
            similar = recommender.similar_courses(selected_course, k=6)
            if similar.empty:
                st.info("No course has a positive similarity with this course.")
            else:
                similar_display = pd.DataFrame(
                    {
                        "Course": similar["course_name"].astype(str),
                        "Institution": similar["institution"].astype(str),
                        "Similarity": similar["similarity"].round(4),
                        "Mean rating": similar["mean_rating"].round(2),
                        "Coursera": [safe_url(u) for u in similar["course_url"]],
                    }
                )
                st.dataframe(
                    similar_display,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Similarity": st.column_config.NumberColumn(format="%.4f"),
                        "Mean rating": st.column_config.NumberColumn(format="%.2f"),
                        "Coursera": link_column(),
                    },
                )
                st.caption("Cosine similarity from the saved 604 x 604 item-item matrix.")
        with right:
            st.markdown("##### Association rules involving this course")
            involving = recommender.rules_involving(selected_course)
            if involving.empty:
                st.info("No strong association rule involves this course.")
            else:
                rules_display = pd.DataFrame(
                    {
                        "If completed": involving["antecedents"].astype(str),
                        "Then": involving["consequents"].astype(str),
                        "Support": involving["support"].round(5),
                        "Confidence": involving["confidence"].round(3),
                        "Lift": involving["lift"].round(2),
                        "Role": involving["role"].astype(str),
                    }
                )
                st.dataframe(
                    rules_display,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Support": st.column_config.NumberColumn(format="%.5f"),
                        "Confidence": st.column_config.NumberColumn(format="%.3f"),
                        "Lift": st.column_config.NumberColumn(format="%.2f"),
                    },
                )
                st.caption(
                    f"{len(involving)} rule(s) mention this course; Role is the rule side."
                )

    # --- Tab 4: Insights -------------------------------------------------
    with tab_insights:
        render_insights_tab(recommender, rules_frame, metadata)


main()
