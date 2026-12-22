"""Streamlit entry point. Run from the application directory."""

import hashlib
import io
import pickle
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dfa.assets import (
    ASSETS,
    COMPARE,
    ENCODER_DIR,
    HYBRID,
    METHODS,
    asset_issues,
    asset_signature,
    model_directory,
)
from dfa.audio import (
    AudioError,
    FORMAT_MIME,
    SAMPLE_RATE,
    WINDOW_SECONDS,
    decode_audio,
    windows_4s,
)
from dfa.charts import (
    benchmark_chart,
    prediction_chart,
    robustness_chart,
    spectrogram,
    waveform,
)
from dfa.fusion import verdict
from dfa.inference import (
    CONDITIONS,
    ORIGINAL,
    Analysis,
    analyze,
    condition_audio,
    visible_methods,
)
from dfa.models import load_model
from dfa.science import EXTERNAL, INTERNAL

BASE = Path(__file__).resolve().parent
DIRECTORY = model_directory()
MODEL_MODES = (COMPARE, *METHODS)
PAGES = ("Analyse audio", "Robustesse", "Résultats scientifiques")
PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False}
METHOD_DESCRIPTIONS = {
    METHODS[0]: "Spectrogramme log-Mel et attention spectro-temporelle.",
    METHODS[1]: "Représentation du signal et régression logistique.",
    METHODS[2]: "Pondération adaptative des deux scores par enregistrement.",
}
VERDICT_NOTE = (
    "Le score Fake exprime la sortie du modèle au seuil de 0,50. "
    "Le verdict est expérimental. L’authenticité reste à établir."
)
INFERENCE_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    ImportError,
    AttributeError,
    KeyError,
    EOFError,
    pickle.UnpicklingError,
)


@st.cache_resource(max_entries=3, show_spinner=False)
def cached_model(model: str, directory: str, signature: tuple):
    return load_model(model, Path(directory))


def plot(fig, key: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, config=PLOT_CONFIG, width="stretch")


def hero(title: str, summary: str) -> None:
    heights = [
        16,
        24,
        17,
        38,
        62,
        48,
        23,
        75,
        94,
        53,
        32,
        66,
        102,
        74,
        35,
        48,
        85,
        119,
        80,
        47,
        77,
        101,
        66,
        39,
        28,
        58,
        80,
        53,
        21,
        36,
        20,
        12,
    ]
    motif = "".join(f'<i style="height:{height}px"></i>' for height in heights)
    st.html(
        f'<div class="hero"><div class="hero-wave" aria-hidden="true">{motif}</div>'
        f'<div class="overline">Deepfake Audio Detection</div>'
        f"<h1>{title}</h1><p>{summary}</p></div>"
    )


def sidebar():
    with st.sidebar:
        st.html(
            '<div class="brand"><div class="brand-icon" aria-hidden="true">'
            '<i style="height:8px"></i><i style="height:16px"></i>'
            '<i style="height:22px"></i><i style="height:13px"></i><i style="height:6px"></i>'
            '</div><div><div class="brand-label">Deepfake Audio</div>'
            '<div class="brand-meta">Master en intelligence artificielle</div></div></div>'
        )
        page = st.radio("Navigation", PAGES)
        st.divider()
        upload = st.file_uploader(
            "Importer un audio", type=("wav", "mp3", "flac"), key="audio_upload"
        )
        st.caption("WAV, MP3 ou FLAC · 32 Mio et 120 s maximum")
        issues_by_mode = {
            candidate: asset_issues(DIRECTORY, candidate) for candidate in MODEL_MODES
        }
        if "method" not in st.session_state:
            st.session_state.method = next(
                (candidate for candidate in MODEL_MODES if not issues_by_mode[candidate]),
                COMPARE,
            )
        mode = st.selectbox("Méthode", MODEL_MODES, key="method")
    return page, upload, mode, issues_by_mode[mode]


def show_unavailable(mode: str, issues: dict[str, str]) -> None:
    if not issues:
        return
    heading = "Comparaison indisponible" if mode == COMPARE else f"{mode} indisponible"
    files = "\n".join(
        f"- **{model}** · `{name}` · {issues[name]}"
        for model, names in ASSETS.items()
        for name in names
        if name in issues
    )
    st.warning(f"**{heading}**\n\nDossier vérifié · `{DIRECTORY}`\n\n{files}")
    if any(name.startswith(f"{ENCODER_DIR}/") for name in issues):
        st.caption(
            "Pour récupérer l’encodeur Wav2Vec2, exécutez `python get_assets.py --encoder` "
            "depuis le dossier de l’application."
        )


def current_audio(upload):
    state = st.session_state
    if upload is None:
        state.pop("audio_session", None)
        return None
    try:
        raw = upload.getvalue()
    except AttributeError:
        return None
    key = (upload.name, hashlib.sha256(raw).hexdigest())
    if "audio_session" not in state or state.audio_session["key"] != key:
        state.audio_session = {"key": key, "results": {}}
        try:
            state.audio_session["audio"] = decode_audio(raw, upload.name)
        except AudioError as exc:
            state.audio_session["error"] = str(exc)
        else:
            state.audio_session["windows"] = windows_4s(
                state.audio_session["audio"].signal
            )
    return state.audio_session


def load_resource(name: str):
    try:
        return cached_model(name, str(DIRECTORY), asset_signature(DIRECTORY, name))
    except INFERENCE_ERRORS as exc:
        raise RuntimeError(f"{name} indisponible au chargement. {exc}") from exc


def sync_predictions(session: dict) -> None:
    signature = {}
    for model in ASSETS:
        try:
            signature[model] = asset_signature(DIRECTORY, model)
        except OSError:
            continue
    previous = session.get("signature", {})
    changed = {model for model in ASSETS if previous.get(model) != signature.get(model)}
    if changed:
        changed.add(HYBRID)
        for result in session["results"].values():
            for model in changed:
                result.predictions.pop(model, None)
            result.fusion_ms = 0.0
    session["signature"] = signature


def completed(result: Analysis | None, methods: tuple[str, ...]) -> bool:
    return result is not None and all(method in result.predictions for method in methods)


def run(session: dict, mode: str, conditions: tuple[str, ...]) -> None:
    results = session["results"]
    methods = visible_methods(mode)
    refresh = all(completed(results.get(condition), methods) for condition in conditions)
    with st.spinner("Inférence CPU en cours…", show_time=True):
        for condition in conditions:
            results[condition] = analyze(
                session["windows"],
                mode,
                condition,
                load_resource,
                results.get(condition),
                refresh=refresh,
            )


def display_data_problem(session: dict | None) -> bool:
    if session is None:
        st.html(
            '<div class="cta-empty"><h2>Importer un audio pour commencer</h2>'
            "<p>Choisissez un fichier depuis le panneau latéral. Vous pourrez écouter le signal, "
            "explorer son spectrogramme et comparer les modèles.</p></div>"
        )
        return True
    if "error" in session:
        st.error(session["error"])
        return True
    return False


def signal_panels(session: dict, upload) -> None:
    audio, windows = session["audio"], session["windows"]
    duration = f"{audio.duration:.2f} s".replace(".", ",")
    cols = st.columns(4)
    for col, (label, value) in zip(
        cols,
        (
            ("Durée", duration),
            ("Fréquence source", f"{audio.sample_rate_original / 1000:g} kHz"),
            ("Canaux", audio.channels),
            ("Fenêtres", len(windows)),
        ),
    ):
        col.metric(label, value)
    st.audio(upload.getvalue(), format=FORMAT_MIME[audio.format])
    st.caption(
        "Signal d’analyse mono · 16 kHz. Les zones turquoise marquent les passages échantillonnés."
    )
    charts_left, charts_right = st.columns(2, gap="medium")
    if "figures" not in session:
        session["figures"] = waveform(audio.signal, windows), spectrogram(
            audio.signal, windows
        )
    waveform_plot, spectrogram_plot = session["figures"]
    with charts_left, st.container(border=True):
        st.markdown("**Forme d’onde**")
        plot(waveform_plot, "waveform")
    with charts_right, st.container(border=True):
        st.markdown("**Spectrogramme**")
        plot(spectrogram_plot, "spectrogram")


def window_table(
    windows: tuple, result: Analysis | None = None, methods: tuple = ()
) -> pd.DataFrame:
    rows = []
    for index, segment in enumerate(windows, start=1):
        left, right = segment.span
        row = {
            "Fenêtre": index,
            "Début (s)": round(left, 3),
            "Fin audio (s)": round(right, 3),
            "Complément (s)": round(WINDOW_SECONDS - (right - left), 3),
        }
        if result:
            for method in methods:
                pred = result.predictions.get(method)
                if pred and pred.windows:
                    row[f"{method} · score Fake"] = (
                        f"{100 * pred.windows[index - 1]:.2f} %"
                    )
        rows.append(row)
    return pd.DataFrame(rows)


def predicted(result: Analysis, methods: tuple[str, ...]) -> None:
    cols = st.columns(len(methods), gap="medium")
    chart = []
    for col, method in zip(cols, methods):
        prediction = result.predictions[method]
        label = verdict(prediction.score)
        with col, st.container(border=True):
            st.markdown(f"**{method}**")
            st.metric("Verdict", label)
            st.markdown(
                f"Score Fake **{prediction.score:.2%}** · **{prediction.inference_ms:.1f} ms**"
            )
            if prediction.aasist_weight is not None:
                st.caption(
                    f"Poids AASIST {prediction.aasist_weight:.0%} · score agrégé par fichier"
                )
        chart.append((method, prediction.score, label))
    plot(prediction_chart(chart), "scores")
    st.caption(
        "Temps CPU par fichier, hors chargement et décodage. Le temps hybride inclut les deux branches."
    )


def analysis_page(session, upload, mode, issues) -> None:
    hero(
        "Analyse audio",
        "Explorez le signal, puis comparez les prédictions sur les mêmes extraits.",
    )
    if display_data_problem(session):
        show_unavailable(mode, issues)
        with st.expander("Méthodes disponibles"):
            for name, summary in METHOD_DESCRIPTIONS.items():
                st.markdown(f"**{name}** · {summary}")
        return
    signal_panels(session, upload)
    silent = session["audio"].silent
    if silent:
        st.warning(
            "Le signal mono est silencieux ou quasi silencieux. L’analyse ne produit aucun verdict."
        )
    st.subheader("Détection")
    st.caption(VERDICT_NOTE)
    show_unavailable(mode, issues)
    methods = visible_methods(mode)
    results = session["results"]
    label = (
        "Relancer l’analyse"
        if completed(results.get(ORIGINAL), methods)
        else "Lancer l’analyse"
    )
    if st.button(
        label, key="analyze_audio", type="primary", disabled=silent or bool(issues)
    ):
        try:
            run(session, mode, (ORIGINAL,))
        except INFERENCE_ERRORS as exc:
            st.error(f"Analyse interrompue. {exc}")
    result = results.get(ORIGINAL) if not issues else None
    if completed(result, methods):
        predicted(result, methods)
    with st.expander("Fenêtres analysées"):
        st.dataframe(
            window_table(session["windows"], result, methods),
            hide_index=True,
            width="stretch",
        )


def _listening_wav(signal: np.ndarray) -> bytes:
    samples = (np.clip(signal, -1, 1) * 32767).astype("<i2")
    destination = io.BytesIO()
    with wave.open(destination, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())
    return destination.getvalue()


def perturbation_preview(session: dict) -> None:
    with st.expander("Écouter une fenêtre dans les trois conditions"):
        windows = session["windows"]
        index = st.selectbox(
            "Fenêtre", range(len(windows)), format_func=lambda i: f"Fenêtre {i + 1}"
        )
        if st.button("Préparer l’écoute", key="preview"):
            try:
                session["preview"] = (
                    index,
                    tuple(
                        _listening_wav(condition_audio((windows[index],), name)[0])
                        for name in CONDITIONS
                    ),
                )
            except AudioError as exc:
                st.error(str(exc))
        preview = session.get("preview")
        if preview and preview[0] == index:
            for col, name, audio in zip(st.columns(3), CONDITIONS, preview[1]):
                with col:
                    st.markdown(f"**{name}**")
                    st.audio(audio, format="audio/wav")


def robustness_page(session, upload, mode, issues) -> None:
    hero(
        "Robustesse",
        "Observez si le verdict change sous bruit blanc ou après compression MP3.",
    )
    show_unavailable(mode, issues)
    if display_data_problem(session):
        return
    audio = session["audio"]
    st.caption(
        f"{upload.name} · {audio.duration:.2f} s · {len(session['windows'])} fenêtre(s)"
    )
    if audio.silent:
        st.warning(
            "Le signal mono est silencieux ou quasi silencieux. Le stress-test est désactivé."
        )
        return
    st.caption(
        "Les trois conditions utilisent les mêmes fenêtres. Les écarts mesurent la stabilité des scores "
        "sur ce fichier."
    )
    methods = visible_methods(mode)
    results = session["results"]
    label = (
        "Relancer le test de robustesse"
        if all(completed(results.get(condition), methods) for condition in CONDITIONS)
        else "Lancer le test de robustesse"
    )
    if st.button(label, key="analyze_robustness", type="primary", disabled=bool(issues)):
        try:
            run(session, mode, CONDITIONS)
        except INFERENCE_ERRORS as exc:
            st.error(f"Analyse interrompue. {exc}")
    if not issues and all(
        completed(results.get(condition), methods) for condition in CONDITIONS
    ):
        scores = {
            name: [results[c].predictions[name].score for c in CONDITIONS]
            for name in methods
        }
        plot(robustness_chart(list(CONDITIONS), scores), "stress_scores")
        rows = []
        for name, values in scores.items():
            for condition, score in zip(CONDITIONS, values):
                rows.append(
                    {
                        "Modèle": name,
                        "Condition": condition,
                        "Score Fake": f"{score:.2%}",
                        "Écart au signal original": f"{100 * (score - values[0]):+.2f} pts",
                        "Verdict": verdict(score),
                        "Bascule": (
                            "Oui" if verdict(score) != verdict(values[0]) else "—"
                        ),
                    }
                )
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(VERDICT_NOTE)
    perturbation_preview(session)


def science_page() -> None:
    hero(
        "Résultats scientifiques",
        "Performance mesurée sur des enregistrements dont la classe est connue.",
    )
    cols = st.columns(3)
    cols[0].metric("Fusion · 1DFA", "99,0 %", help="200 sources · 2 locuteurs de test")
    cols[1].metric(
        "Fusion · In-The-Wild",
        "49,0 %",
        help="1 000 extraits équilibrés · 54 locuteurs",
    )
    cols[2].metric("AASIST multi-domaines · externe", "52,5 %")
    with st.container(border=True):
        st.markdown("**Comparaison sur l’audio sans perturbation ajoutée**")
        plot(benchmark_chart(INTERNAL, EXTERNAL), "science_benchmark")
    left, right = st.tabs(("1DFA · 200 sources", "In-The-Wild · 1 000 sources"))
    columns = ("Modèle", "Sans perturbation", "MP3 64 kb/s", "Bruit 20 dB SNR")
    for panel, values in ((left, INTERNAL), (right, EXTERNAL)):
        with panel:
            rows = [
                [row[0], *(f"{v:.1f} %" if v is not None else "—" for v in row[1:])]
                for row in values
            ]
            st.dataframe(
                pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch"
            )
    st.subheader("Limites de généralisation")
    st.markdown(
        "- **1DFA** associe la classe aux canaux et au codec historiques. Le test couvre deux locuteurs.\n"
        "- **In-The-Wild** donne à la fusion une AUC de 0,503 et un rappel Fake de 10,8 %. "
        "Le gain de l’AASIST après adaptation est de 1,5 point sur les mêmes extraits "
        "(McNemar exact, p = 0,333).\n"
        "- L’accuracy ci-dessus mesure la proportion de classes correctes sur un corpus étiqueté. "
        "Le score Fake de l’onglet d’analyse correspond à la sortie du modèle pour un fichier."
    )
    st.caption(
        "[Synthèse 06](https://drive.google.com/file/d/1exzCE4p0Z6pgzXLf3Rmh9jJOabF93dul/view)"
        " · [Test externe 11](https://drive.google.com/file/d/1Yn9FITyrfhyt27Vo0uTQ-f0avu4jF5hy/view)"
        " · [Comparaison externe 14](https://drive.google.com/file/d/1SVAxmkogvg3Vd9JvQ2glai_pCqMOL-cq/view)"
    )


def main() -> None:
    st.set_page_config(
        page_title="Deepfake Audio Detection", page_icon="🎧", layout="wide"
    )
    st.html(BASE / "style.css")
    page, upload, mode, issues = sidebar()
    session = current_audio(upload)
    if page == PAGES[2]:
        science_page()
        return
    if session and "audio" in session:
        sync_predictions(session)
    if page == PAGES[0]:
        analysis_page(session, upload, mode, issues)
    else:
        robustness_page(session, upload, mode, issues)


if __name__ == "__main__":
    main()
