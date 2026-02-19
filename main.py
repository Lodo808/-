import numpy as np
import ramanspy as rp
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from pathlib import Path
import pandas as pd
from scipy.special import wofz
from scipy.integrate import trapezoid
from scipy import sparse
from scipy.sparse.linalg import spsolve
from lmfit.models import VoigtModel
from typing import Optional, Dict, List, Tuple
import re

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database_sim"
RESULTS_DIR = BASE_DIR / "risultati"
RESULTS_DIR.mkdir(exist_ok=True)


# BASELINE + PREPROCESS
def als_baseline(y, lam=1e5, p=0.01, niter=10):
    L = len(y)
    if L < 3:
        return np.zeros_like(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L-2))
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w*y)
        w = p * (y > z) + (1-p) * (y < z)
    return z

def preprocess_spectrum(axis, data, check_threshold=0.02):
    mx = np.max(data) if np.max(data) != 0 else 1.0
    norm_data = data / mx

    k: int = max(1, int(0.05 * len(norm_data)))
    part = np.partition(norm_data, k - 1)
    low_mean = float(np.mean(part[:k]))

    coeffs = np.polyfit(axis, norm_data, 1)
    slope = abs(coeffs[0])

    if abs(low_mean) < check_threshold and slope < check_threshold:
        return data, False
    else:
        baseline = als_baseline(data, lam=1e5, p=0.01)
        corrected = data - baseline
        return corrected, True

# LOAD CSV
def load_clean_spectrum(path):
    try:
        data = np.loadtxt(path, delimiter=',', comments='#')
    except Exception:
        clean_data = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip().strip(",")
                if not line:
                    continue
                parts = line.replace(",", " ").split()
                if len(parts) >= 2:
                    try:
                        x = float(parts[0])
                        y = float(parts[1])
                        clean_data.append([x, y])
                    except ValueError:
                        continue
        data = np.array(clean_data)

    shift, intensity = data[:, 0], data[:, 1]
    return shift, intensity

# modelli lorentz/voigt "manuali"
def lorentzian(x, A, x0, gamma):
    return (A / np.pi) * (0.5 * gamma) / ((x - x0)**2 + (0.5 * gamma)**2)

def multi_lorentzian(x, *params):
    n = len(params) // 3
    y = np.zeros_like(x)
    for i in range(n):
        A, x0, gamma = params[3*i:3*(i+1)]
        y += lorentzian(x, A, x0, gamma)
    return y

def voigt(x, A, x0, sigma, gamma):
    z = ((x - x0) + 1j*gamma) / (sigma*np.sqrt(2))
    return A * np.real(wofz(z)) / (sigma*np.sqrt(2*np.pi))

# FIT MULTI-VOIGT (lmfit) - migliorato
def fit_multi_voigt_lmfit(axis, data, peak_positions, window=40, init_halfwin=10):
    if peak_positions is None:
        return None

    peak_positions = np.asarray(list(peak_positions), dtype=float)
    if peak_positions.size == 0:
        return None

    peak_positions = np.unique(np.round(peak_positions, 6))
    peak_positions.sort()

    lo = peak_positions[0] - window
    hi = peak_positions[-1] + window
    mask = (axis >= lo) & (axis <= hi)
    x_fit = axis[mask]
    y_fit = data[mask]

    if x_fit.size < 6:
        return None
    if not np.all(np.isfinite(y_fit)):
        return None

    model = None
    params = None

    def _init_amp_for_peak(p):
        m = (x_fit >= p - init_halfwin) & (x_fit <= p + init_halfwin)
        if np.count_nonzero(m) >= 3:
            area_local = trapezoid(np.maximum(y_fit[m], 0.0), x_fit[m])
            if np.isfinite(area_local) and area_local > 0:
                return area_local
        area_global = trapezoid(np.maximum(y_fit, 0.0), x_fit)
        area_global = area_global if (np.isfinite(area_global) and area_global > 0) else 1.0
        return area_global / max(1, peak_positions.size)

    for i, p in enumerate(peak_positions):
        prefix = f"p{i}_"
        vmodel = VoigtModel(prefix=prefix)
        amp0 = _init_amp_for_peak(p)

        if model is None:
            model = vmodel
            params = vmodel.make_params(center=p, sigma=3.0, gamma=5.0, amplitude=amp0)
        else:
            model += vmodel
            params.update(vmodel.make_params(center=p, sigma=3.0, gamma=5.0, amplitude=amp0))

        params[f"{prefix}center"].set(min=p - 10, max=p + 10, vary=True)
        params[f"{prefix}sigma"].set(min=0.1, max=40, vary=True)
        params[f"{prefix}gamma"].set(min=0.1, max=40, vary=True)
        params[f"{prefix}amplitude"].set(min=0)

    try:
        result = model.fit(y_fit, params, x=x_fit)
    except Exception:
        return None

    components = result.eval_components(x=x_fit)
    total_model = result.best_fit

    fits = []
    for i, p in enumerate(peak_positions):
        prefix = f"p{i}_"
        comp_y = components.get(prefix, np.zeros_like(x_fit))

        area = trapezoid(comp_y, x_fit) if comp_y.size > 1 else 0.0
        height = float(np.max(comp_y)) if comp_y.size > 0 else 0.0

        fits.append({
            "peak_x": float(result.best_values.get(f"{prefix}center", p)),
            "area": float(area),
            "height": float(height),
            "sigma": float(result.best_values.get(f"{prefix}sigma", np.nan)),
            "gamma": float(result.best_values.get(f"{prefix}gamma", np.nan)),
            "x_fit": x_fit,
            "y_fit": y_fit,
            "y_comp": comp_y,
            "y_fit_model": total_model
        })

    return fits, x_fit, y_fit, total_model

# COMPATIBILITY SCORE (picchi)
def compatibility_score(query_bands, db_bands, delta_x=8, area_tol=0.25, min_height_frac=0.05):
    if not query_bands or not db_bands:
        return 0.0

    max_height_q = max(b['height'] for b in query_bands)
    max_height_d = max(b['height'] for b in db_bands)

    query_bands = [b for b in query_bands if b['height'] >= min_height_frac * max_height_q]
    db_bands    = [b for b in db_bands    if b['height'] >= min_height_frac * max_height_d]
    if len(query_bands) == 0 or len(db_bands) == 0:
        return 0.0

    xq_all = np.array([b['peak_x'] for b in query_bands])
    xd_all = np.array([b['peak_x'] for b in db_bands])
    if len(xq_all) == len(xd_all) and np.allclose(xq_all, xd_all, atol=1e-3):
        return 100.0

    Amax_ref = max(b['area'] for b in query_bands)
    for qb in query_bands:
        qb['R'] = qb['area'] / Amax_ref if Amax_ref != 0 else 0.0
    for db in db_bands:
        db['R'] = db['area'] / Amax_ref if Amax_ref != 0 else 0.0

    score = 0
    total_criteria = len(query_bands)
    used_db_peaks = set()

    for qb in query_bands:
        xq = qb['peak_x']
        Rq = qb['R']

        diffs = [abs(b['peak_x'] - xq) for b in db_bands]
        nearest_idx = int(np.argmin(diffs))
        xd = db_bands[nearest_idx]['peak_x']
        Rd = db_bands[nearest_idx]['R']
        used_db_peaks.add(nearest_idx)

        dx = abs(xd - xq)
        cond_x = dx <= delta_x

        if cond_x:
            score += 1
            if Rq > 0:
                rel_diff_R = abs(Rd - Rq) / Rq
                cond_R = rel_diff_R <= area_tol
            else:
                cond_R = False

            if cond_R:
                score += 1   

            used_db_peaks.add(nearest_idx)

        else:
            score += 0

    extra_peaks = len(db_bands) - len(used_db_peaks)
    if extra_peaks > 0:
        score -= extra_peaks

    compatibility = 100 * score / (2 * len(query_bands))
    return max(0, min(compatibility, 100))


def extract_voigt_features(
    shift: np.ndarray,
    intensity: np.ndarray,
    range_min: float,
    range_max: float,
    prominence: float = 0.02,
    distance: int = 5,
    top_n: int = 8,
) -> Optional[np.ndarray]:

    y_corr, _ = preprocess_spectrum(shift, intensity)

    # taglia range
    m = (shift >= range_min) & (shift <= range_max)
    if np.count_nonzero(m) < 10:
        return None
    x = shift[m].astype(float)
    y = y_corr[m].astype(float)

    # normalizzazione robusta (evita scale diverse)
    denom = float(np.max(np.abs(y))) if np.max(np.abs(y)) != 0 else 1.0
    y = y / denom

    # trova picchi
    peaks_idx, _ = find_peaks(y, prominence=prominence, distance=distance)
    peak_pos = x[peaks_idx]

    # se nessun picco: ritorna vettore nullo (ma valido)
    if peak_pos.size == 0:
        n_peaks_found = 0.0
        total_area_norm = 0.0
        per_peak = np.zeros(top_n * 5, dtype=float)
        return np.concatenate([[n_peaks_found, total_area_norm], per_peak])

    # fit multi-voigt
    res = fit_multi_voigt_lmfit(x, y, peak_pos)
    if not res:
        heights = y[peaks_idx]
        order = np.argsort(-heights)
        peak_pos = peak_pos[order]
        heights = heights[order]
        heights = heights[:top_n]
        peak_pos = peak_pos[:top_n]

        hmax = float(np.max(heights)) if heights.size else 1.0
        n_peaks_found = float(len(heights))
        total_area_norm = float(trapezoid(np.maximum(y, 0.0), x))

        vec = [n_peaks_found, total_area_norm]
        for i in range(top_n):
            if i < len(heights):
                vec += [float(peak_pos[i]), 0.0, float(heights[i] / hmax), 0.0, 0.0]
            else:
                vec += [0.0, 0.0, 0.0, 0.0, 0.0]
        return np.array(vec, dtype=float)

    fits, _, _, _ = res

    # ordina i picchi per height decrescente e prendi top_n
    fits_sorted = sorted(fits, key=lambda d: d.get("height", 0.0), reverse=True)[:top_n]

    heights = np.array([f["height"] for f in fits_sorted], dtype=float)
    areas = np.array([f["area"] for f in fits_sorted], dtype=float)

    hmax = float(np.max(heights)) if heights.size else 1.0
    amax = float(np.max(areas)) if areas.size else 1.0

    n_peaks_found = float(len(fits_sorted))
    total_area_norm = float(trapezoid(np.maximum(y, 0.0), x))

    vec = [n_peaks_found, total_area_norm]

    # per-picco: [center, area_norm, height_norm, sigma, gamma]
    for i in range(top_n):
        if i < len(fits_sorted):
            f = fits_sorted[i]
            center = float(f.get("peak_x", 0.0))
            area_norm = float(f.get("area", 0.0) / amax) if amax != 0 else 0.0
            height_norm = float(f.get("height", 0.0) / hmax) if hmax != 0 else 0.0
            sigma = float(f.get("sigma", 0.0))
            gamma = float(f.get("gamma", 0.0))
            vec += [center, area_norm, height_norm, sigma, gamma]
        else:
            vec += [0.0, 0.0, 0.0, 0.0, 0.0]

    return np.array(vec, dtype=float)

# ML PART
def label_from_filename(file: Path) -> str:
    stem = file.stem.strip()
    m = re.match(r"^(.*?)(?:_0*\d+)?$", stem)
    label = m.group(1) if m else stem
    return label

def choose_reference_axis(files: List[Path], range_min: float, range_max: float) -> np.ndarray:
    for f in files:
        if f.name.lower() == "labels.csv":
            continue
        shift, intensity = load_clean_spectrum(f)
        m = (shift >= range_min) & (shift <= range_max)
        if np.count_nonzero(m) >= 10:
            return shift[m].astype(float)
    raise RuntimeError("Nessun file valido per creare reference axis nel range scelto.")

def vectorize_features(file: Path, range_min: float, range_max: float) -> Optional[np.ndarray]:
    shift, intensity = load_clean_spectrum(file)
    feat = extract_voigt_features(
        shift, intensity,
        range_min=range_min,
        range_max=range_max,
        prominence=0.02,
        distance=5,
        top_n=8
    )
    return feat

def build_dataset_ml(database_dir: Path, range_min: float, range_max: float) -> Tuple[np.ndarray, np.ndarray]:
    files = sorted([p for p in database_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"])
    if not files:
        raise FileNotFoundError(f"Nessun CSV trovato in {database_dir}")

    X_list: List[np.ndarray] = []
    y_list: List[str] = []

    for f in files:
        if f.name.lower() == "labels.csv":
            continue

        vec = vectorize_features(f, range_min, range_max)
        if vec is None:
            continue

        y_list.append(label_from_filename(f))
        X_list.append(vec)

    if len(X_list) == 0:
        raise RuntimeError("Dataset vuoto: nessun file valido nel range scelto.")

    X = np.vstack(X_list).astype(float)
    y = np.array(y_list, dtype=str)
    return X, y


def make_ml_model() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.99, random_state=42)),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)),
    ])

def train_ml(database_dir: Path, range_min: float, range_max: float, model_path: Path) -> Dict:
    X, y = build_dataset_ml(database_dir, range_min, range_max)
    model = make_ml_model()
    model.fit(X, y)

    payload = {
        "model": model,
        "range_min": float(range_min),
        "range_max": float(range_max),
        "feature_kind": "voigt_top8",
        "classes": list(model.named_steps["clf"].classes_)
    }
    joblib.dump(payload, model_path)

    print(f"\n✅ [ML] Addestramento completato: {X.shape[0]} spettri, {len(set(y))} classi.")
    print(f"💾 [ML] Modello salvato in: {model_path}")
    return payload

def load_ml(model_path: Path) -> Dict:
    return joblib.load(model_path)

def predict_ml(payload: Dict, incognito_file: Path, top_k: int = 3) -> None:
    model: Pipeline = payload["model"]
    range_min: float = payload["range_min"]
    range_max: float = payload["range_max"]

    vec = vectorize_features(incognito_file, range_min, range_max)
    if vec is None:
        raise RuntimeError(f"[ML] File incognito non utilizzabile nel range scelto: {incognito_file}")

    proba = model.predict_proba(vec.reshape(1, -1))[0]
    classes = model.named_steps["clf"].classes_
    order = np.argsort(-proba)

    pred = classes[order[0]]
    print(f"\n🔎 [ML] Incognito: {incognito_file.name}")
    print(f"➡️ [ML] Predizione: {pred} (confidenza={proba[order[0]]:.3f})")

    best_class = classes[order[0]]
    best_prob = proba[order[0]]

    print(f"\n🏆 Miglior match: {best_class} ({best_prob:.3f})")

def evaluate_ml_if_possible(database_dir: Path, range_min: float, range_max: float, test_size: float = 0.25) -> None:
    X, y = build_dataset_ml(database_dir, range_min, range_max)
    unique, counts = np.unique(y, return_counts=True)

    if np.min(counts) < 2 or X.shape[0] < 10:
        print("\nℹ️ [ML] Valutazione saltata: servono più campioni per classe (minimo 2) e più dati totali.")
        return

    n_samples = X.shape[0]
    n_classes = len(unique)

    min_test_frac = n_classes / n_samples
    effective_test_size = max(test_size, min_test_frac)

    if effective_test_size >= 0.8:
        print("\nℹ️ [ML] Troppo pochi dati per hold-out stratificato sensato. Usa cross-validation (vedi sotto).")
        return

    Xtr, Xte, ytr, yte = train_test_split(
        X, y,
        test_size=effective_test_size,
        random_state=42,
        stratify=y
    )

    model = make_ml_model()
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)

    print(f"\n📈 [ML] Hold-out accuracy: {acc:.4f}")
    print(classification_report(yte, pred, digits=4))

    classes = list(model.named_steps["clf"].classes_)
    cm = confusion_matrix(yte, pred, labels=classes)

    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="viridis", colorbar=True, values_format="d")
    plt.xticks(rotation=45, ha="right")
    ax.set_title("Confusion Matrix (hold-out)")
    plt.tight_layout()
    plt.show(block=False)

    proba = model.predict_proba(Xte)
    y_bin = label_binarize(yte, classes=classes)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC One-vs-Rest (hold-out)")
    ax.legend()
    plt.tight_layout()
    plt.show()

# ALGO MAIN PART
def run_algorithmic():
    ref_min = float(input("Inserisci ref_min (cm⁻¹) per normalizzazione (0 per automatico): "))
    ref_max = float(input("Inserisci ref_max (cm⁻¹) per normalizzazione (0 per automatico): "))

    range_min = float(input("Inserisci range minimo (cm⁻¹): "))
    range_max = float(input("Inserisci range massimo (cm⁻¹): "))
    threshold = float(input("Inserisci soglia minima di somiglianza (%): ")) / 100.0

    delta_x = float(input("Inserisci tolleranza Δ (cm⁻¹) per compatibilità (default 8): ") or 8.0)

    def ask_query_file() -> Path:
        while True:
            query_path_str = input(
                "Percorso file query (invio = 1.csv accanto allo script): "
            ).strip()

            query_file = Path(query_path_str) if query_path_str else (BASE_DIR / "1.csv")

            if query_file.exists():
                return query_file

            print(f"\n❌ File non trovato: {query_file}")
            choice = input(
                "Vuoi [R]iprova / [C]reare un nuovo CSV / [Q]uit? "
            ).strip().upper()

            if choice == "R":
                continue

            elif choice == "C":
                print("\n📄 Creazione nuovo file CSV")
                new_name = input("Nome del nuovo file (es: nuovo.csv): ").strip()
                if not new_name.lower().endswith(".csv"):
                    new_name += ".csv"

                new_path = BASE_DIR / new_name
                if new_path.exists():
                    print("⚠️ Il file esiste già, riprova.")
                    continue

                # template minimale
                with open(new_path, "w") as f:
                    f.write("# shift(cm-1), intensity\n")
                    f.write("400,0\n")
                    f.write("401,0\n")

                print(f"✅ File creato: {new_path}")
                print("✏️ Compilalo con i dati Raman e rilancia lo script.")
                return new_path

            elif choice == "Q":
                raise SystemExit("⛔ Uscita richiesta dall'utente.")

            else:
                print("⚠️ Scelta non valida.")

    QUERY_FILE = ask_query_file()
    if not QUERY_FILE.exists():
        raise FileNotFoundError(f"File query non trovato: {QUERY_FILE}")

    query_shift, query_intensity = load_clean_spectrum(QUERY_FILE)

    query_intensity, corrected = preprocess_spectrum(query_shift, query_intensity)
    print("✔️ Baseline corretta nella query" if corrected else "ℹ️ Query già a posto, nessuna correzione")

    query_spectrum = rp.Spectrum(query_intensity, query_shift)

    mask_q = (query_spectrum.spectral_axis >= range_min) & (query_spectrum.spectral_axis <= range_max)
    query_axis = query_spectrum.spectral_axis[mask_q]
    query_data = query_spectrum.spectral_data[mask_q]

    peaks_query_idx, _ = find_peaks(query_data, prominence=0.02, distance=5)
    query_peaks_x = query_axis[peaks_query_idx]

    ref_peak_x: Optional[float] = None
    ref_height_q: Optional[float] = None

    if ref_min == 0 and ref_max == 0:
        if len(query_peaks_x) > 0:
            best_idx = int(np.argmax([query_data[int(np.argmin(np.abs(query_axis - x)))] for x in query_peaks_x]))
            ref_peak_x = float(query_peaks_x[best_idx])
            ref_height_q = float(query_data[int(np.argmin(np.abs(query_axis - ref_peak_x)))])
        else:
            if np.any(mask_q):
                idx = int(np.argmax(query_data))
                ref_peak_x = float(query_axis[idx])
                ref_height_q = float(query_data[idx])
            else:
                idx = int(np.argmax(query_spectrum.spectral_data))
                ref_peak_x = float(query_spectrum.spectral_axis[idx])
                ref_height_q = float(query_spectrum.spectral_data[idx])
    else:
        mask_ref = (query_axis >= ref_min) & (query_axis <= ref_max)
        if np.any(mask_ref):
            sub_x = query_axis[mask_ref]
            sub_y = query_data[mask_ref]
            peaks_sub, _ = find_peaks(sub_y, prominence=0.01)
            if len(peaks_sub) > 0:
                rel_idx = peaks_sub[np.argmax(sub_y[peaks_sub])]
                ref_peak_x = float(sub_x[rel_idx])
                ref_height_q = float(sub_y[rel_idx])
            else:
                rel_idx = int(np.argmax(sub_y))
                ref_peak_x = float(sub_x[rel_idx])
                ref_height_q = float(sub_y[rel_idx])
                print("⚠️ Nessun picco nel range di riferimento; normalizzo al massimo locale nel range indicato.")
        else:
            idx = int(np.argmax(query_spectrum.spectral_data))
            ref_peak_x = float(query_spectrum.spectral_axis[idx])
            ref_height_q = float(query_spectrum.spectral_data[idx])
            print("⚠️ Range di riferimento fuori asse; uso massimo globale per normalizzare query.")

    if ref_height_q is None or ref_height_q == 0:
        print("⚠️ Impossibile normalizzare la query: altezza di riferimento nulla.")
    else:
        query_spectrum.spectral_data = query_spectrum.spectral_data / ref_height_q
        query_axis = query_spectrum.spectral_axis[mask_q]
        query_data = query_spectrum.spectral_data[mask_q]

    if ref_peak_x is None:
        raise RuntimeError("ref_peak_x non inizializzato (nessun picco di riferimento trovato nella query).")

    print(f"Picco di riferimento (query): {ref_peak_x:.2f} cm⁻¹")

    # Fit Voigt query
    peaks_query_idx, _ = find_peaks(query_data, prominence=0.02, distance=5)
    query_peaks_x = query_axis[peaks_query_idx]

    query_bands = []
    res = fit_multi_voigt_lmfit(query_axis, query_data, query_peaks_x)
    if res:
        fits, _, _, _ = res
        query_bands.extend(fits)

    if not DATABASE_DIR.exists():
        raise FileNotFoundError(f"Cartella database non trovata: {DATABASE_DIR}")

    results = []

    for file in DATABASE_DIR.iterdir():
        if not file.is_file() or file.suffix.lower() != ".csv":
            continue

        filename = file.name
        shift, intensity = load_clean_spectrum(file)

        intensity, corrected = preprocess_spectrum(shift, intensity)
        print(f"✔️ Baseline corretta per {filename}" if corrected else f"ℹ️ {filename} già a posto, nessuna correzione")

        spec = rp.Spectrum(intensity, shift)

        mask_db_full = (spec.spectral_axis >= range_min) & (spec.spectral_axis <= range_max)
        db_axis_full = spec.spectral_axis[mask_db_full]
        db_data_full = spec.spectral_data[mask_db_full]

        if len(db_axis_full) < 3:
            norm_factor = np.max(spec.spectral_data) if np.max(spec.spectral_data) != 0 else 1.0
        else:
            local_mask = (db_axis_full >= ref_peak_x - 10) & (db_axis_full <= ref_peak_x + 10)
            if np.any(local_mask):
                sub_y = db_data_full[local_mask]
                peaks_local, _ = find_peaks(sub_y, prominence=0.01)
                if len(peaks_local) > 0:
                    rel_idx = peaks_local[np.argmax(sub_y[peaks_local])]
                    norm_factor = float(sub_y[rel_idx])
                else:
                    norm_factor = float(np.max(sub_y))
                    print(f"⚠️ {filename}: nessun picco entro ±10 cm⁻¹; normalizzo al massimo locale nell'intervallo ±10.")
            else:
                norm_factor = np.max(spec.spectral_data) if np.max(spec.spectral_data) != 0 else 1.0
                print(f"⚠️ {filename}: intervallo ±10 fuori asse, normalizzo al massimo globale del file.")

        spec.spectral_data = spec.spectral_data / norm_factor if norm_factor != 0 else spec.spectral_data

        mask_s = (spec.spectral_axis >= range_min) & (spec.spectral_axis <= range_max)
        db_axis = spec.spectral_axis[mask_s]
        db_data = spec.spectral_data[mask_s]
        if len(db_axis) < 3:
            continue

        interp = np.interp(query_axis, db_axis, db_data)

        # cosine similarity (vettori 1D espliciti, evita warning typing)
        q = query_data.ravel()
        d = interp.ravel()
        sim = float(np.dot(q, d) / (np.linalg.norm(q, ord=2) * np.linalg.norm(d, ord=2) + 1e-12))

        if sim >= threshold:
            peaks_db_idx, _ = find_peaks(db_data, prominence=0.015, distance=5)
            db_peaks_x = db_axis[peaks_db_idx]

            db_bands = []
            res_db = fit_multi_voigt_lmfit(db_axis, db_data, db_peaks_x)
            if res_db:
                fits_db, _, _, _ = res_db
                db_bands.extend(fits_db)

                compat = compatibility_score(query_bands, db_bands, delta_x=delta_x)
                print(f"→ Compatibilità con {filename}: {compat:.1f}%")

                results.append({
                    'file': filename,
                    'sim': sim,
                    'compat': compat,
                    'db_axis': db_axis,
                    'db_data': db_data,
                    'db_bands': db_bands,
                })

    # Plot + Tabella
    if len(results) == 0:
        print("⚠️ Nessun match sopra la soglia scelta.")
    else:
        # === GRAFICO ===
        fig1, ax = plt.subplots(figsize=(10, 6))

        ax.plot(query_axis, query_data, label="Reference", color='black', linewidth=2)
        ax.scatter([b['peak_x'] for b in query_bands],
                   [query_data[int(np.argmin(np.abs(query_axis - b['peak_x'])))] for b in query_bands],
                   color='red', label='Picchi Query')
        for b in query_bands:
            ax.plot(b['x_fit'], b['y_fit_model'], 'r--', alpha=0.7)

        colors = ['tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown']
        for i, r in enumerate(results):
            color = colors[i % len(colors)]
            ax.plot(r['db_axis'], r['db_data'],
                    label=f"{r['file']} (sim={r['sim'] * 100:.1f}%, compat={r['compat']:.1f}%)",
                    color=color, alpha=0.7)
            for b in r['db_bands']:
                ax.plot(b['x_fit'], b['y_fit_model'], '--', color=color, alpha=0.6)

        ax.set_xlabel("Shift Raman (cm⁻¹)")
        ax.set_ylabel("Intensità (normalizzata)")
        ax.legend()
        ax.set_title("Fit Voigt dei picchi")
        plt.show(block=False)

        # === TABELLA ===
        table_rows = []

        if len(query_bands) == 0:
            print("Nessun picco in query dopo il fit.")
        else:
            max_q_idx = int(np.argmax([qb['height'] for qb in query_bands]))
            ref_peak_x = query_bands[max_q_idx]['peak_x']
            ref_height_q = query_bands[max_q_idx]['height']  # altezza del picco di riferimento nella query

        # --- Righe Query: ratio rispetto al massimo della query (usiamo 'height') ---
        for i, qb in enumerate(query_bands, start=1):
            ratio_q = (qb['height'] / ref_height_q) if ref_height_q > 0 else np.nan
            table_rows.append([
                "Reference", "-", f"Picco {i}",
                f"{qb['peak_x']:.2f}", "-", "-",  # Peak Q, Peak DB (DB non applicabile qui)
                f"{qb['area']:.5f}", "-", "-",  # Area Q, Area DB (DB non applicabile)
                "-",  # ΔArea (non applicabile per la query)
                f"{qb['sigma']:.2f}", f"{qb['gamma']:.2f}",
                f"{ratio_q:.3f}", "-"  # Ratio Q, Ratio DB (DB non applicabile)
            ])

        for r in results:
            db_bands = r.get('db_bands', [])
            db_centers = [b['peak_x'] for b in db_bands]

            if len(db_centers) > 0:
                idx_ref_db = int(np.argmin(np.abs(np.array(db_centers) - ref_peak_x)))
                ref_height_db = db_bands[idx_ref_db]['height']
            else:
                idx_ref_db = None
                ref_height_db = np.nan

            # intestazione file DB
            table_rows.append([
                f"== {r['file']} ==", f"{r['sim'] * 100:.1f}",
                "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"
            ])

            # per ogni picco della query troviamo il picco DB più vicino e calcoliamo le metriche
            for i, qb in enumerate(query_bands, start=1):
                qp = qb['peak_x']
                aq = qb['area']
                hq = qb['height']

                if len(db_centers) == 0:
                    # nessun picco nel db
                    table_rows.append([
                        r['file'], f"{r['sim'] * 100:.1f}", f"Picco {i}",
                        f"{qp:.2f}", "-", "-", f"{aq:.5f}", "-", "-", "-",
                        f"{qb['sigma']:.2f}", f"{qb['gamma']:.2f}",
                        f"{(hq / ref_height_q if ref_height_q > 0 else np.nan):.3f}", "-"
                    ])
                    continue

                idx_near = int(np.argmin(np.abs(np.array(db_centers) - qp)))
                dbp = db_bands[idx_near]
                dp = dbp['peak_x']
                ad = dbp['area']
                hd = dbp['height']
                sd = dbp['sigma']
                gd = dbp['gamma']

                delta = dp - qp
                flag = "" if abs(delta) <= delta_x else " (fuori soglia)"

                delta_area = ad - aq
                delta_area_pct = (abs(delta_area) / aq * 100) if aq != 0 else np.nan

                # ratio query e ratio database (usiamo 'height' normalizzato come richiesto)
                ratio_q = (hq / ref_height_q) if ref_height_q > 0 else np.nan
                ratio_db = (hd / ref_height_db) if (ref_height_db and ref_height_db > 0) else np.nan

                table_rows.append([
                    r['file'], f"{r['sim'] * 100:.1f}", f"Picco {i}",
                    f"{qp:.2f}", f"{dp:.2f}", f"{delta:+.2f}{flag}",
                    f"{aq:.5f}", f"{ad:.5f}", f"{delta_area:+.5f}", f"{delta_area_pct:.1f}%",
                    f"{sd:.2f}", f"{gd:.2f}",
                    f"{ratio_q:.3f}", f"{ratio_db:.3f}"
                ])

        # intestazione colonne (14 colonne)
        cols = ["File", "Sim (%)", "Picco", "Peak Ref", "Peak DB", "Δ (cm⁻¹)",
                "Area Ref", "Area DB", "ΔArea", "ΔArea %", "Sigma", "Gamma",
                "Ratio Ref", "Ratio DB"]

        # disegno tabella
        fig2, ax2 = plt.subplots(figsize=(13, len(table_rows) * 0.35 + 1))
        ax2.axis("off")

        table = ax2.table(cellText=table_rows, colLabels=cols,
                          cellLoc='center', loc='center')

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.3, 1.2)

        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_text_props(weight='bold', color='black')
                cell.set_facecolor("#DDDDDD")
            elif "==" in str(cell.get_text().get_text()):
                cell.set_text_props(weight='bold', color='blue')
                cell.set_facecolor("#EEEEFF")
            else:
                cell.set_facecolor("white")
            cell.set_edgecolor("gray")
            cell.set_linewidth(0.5)

        ax2.set_title("Tabella confronto picchi (fit Voigt)", fontsize=14, pad=20)
        ax2.set_title("Tabella confronto picchi (fit Voigt)", fontsize=14, pad=20)

    df = pd.DataFrame(table_rows, columns=cols)
    output_path = RESULTS_DIR / "tabella_risultati.csv"
    df.to_csv(output_path, index=False)
    print(f"💾 Tabella salvata in: {output_path}")

    print("Chiudi le finestre grafiche per terminare...")
    plt.show()


def main():
    print("\n=== Modalità ===")
    print("A = Algoritmico (matching + Voigt)")
    print("M = ML supervisionato (train + predict)")
    print("B = Entrambi (A poi M)")
    mode = input("Scegli modalità [A/M/B]: ").strip().upper() or "A"
    while mode not in ("A", "M", "B"):
        mode = input("Valore non valido. Scegli [A/M/B]: ").strip().upper()

    if mode in ("A", "B"):
        run_algorithmic()

    if mode in ("M", "B"):
        if not DATABASE_DIR.exists():
            raise FileNotFoundError(f"Cartella database non trovata: {DATABASE_DIR}")

        print("\n[ML] Cosa vuoi fare?")
        print("1 = Usa modello già trainato")
        print("2 = Train nuovo modello")

        choice = input("Scelta [1/2]: ").strip()
        payload = None

        model_path = RESULTS_DIR / "ink_model.joblib"

        if choice == "1":
            payload = load_ml(model_path)

            if payload is None:
                print("❌ Nessun modello trovato, devi trainare prima")
                return

        elif choice == "2":
            range_min = float(input("\n[ML] Inserisci range minimo (cm⁻¹): "))
            range_max = float(input("[ML] Inserisci range massimo (cm⁻¹): "))

            payload = train_ml(
                DATABASE_DIR,
                range_min,
                range_max,
                model_path
            )

            evaluate_ml_if_possible(DATABASE_DIR, range_min, range_max)

        else:
            print("❌ Scelta non valida")
            return

        inc_path_str = input("\n[ML] Percorso file incognito (file o cartella, invio = salta): ").strip()
        if inc_path_str:
            inc_path = Path(inc_path_str)

            if inc_path.is_file():
                predict_ml(payload, inc_path, top_k=3)

            elif inc_path.is_dir():
                files = sorted(inc_path.glob("*.csv"))
                for f in files:
                    predict_ml(payload, f, top_k=3)

            else:
                print(f"❌ Percorso non valido: {inc_path}")

        print("\n[ML] Fine.")

if __name__ == "__main__":
    main()