import argparse
import base64
import json
import os
import requests
import yaml
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader
from llm_engine import generate_tailored_cv, audit_cv

load_dotenv()


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────

def encode_photo(personal: dict) -> dict:
    """Encode la photo en base64 pour l'intégrer inline dans le HTML."""
    photo_path = personal.get("photo")
    if photo_path and os.path.exists(photo_path):
        ext = photo_path.rsplit(".", 1)[-1].lower()
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        with open(photo_path, "rb") as img_f:
            personal["photo_b64"] = (
                f"data:{mime};base64,{base64.b64encode(img_f.read()).decode()}"
            )
    else:
        personal["photo_b64"] = None
    return personal


def export_pdf(html_path: str, pdf_path: str):
    """Convertit le HTML en PDF via Playwright Chromium."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(Path(html_path).resolve().as_uri(), wait_until="networkidle")
        page.pdf(
            path=pdf_path,
            format="A4",
            print_background=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        browser.close()


def display_meta(meta: dict, audit: dict) -> None:
    """Affiche le rapport qualité dans la console."""
    SEP = "═" * 52
    score_m = meta.get("match_score", "?")
    profile  = meta.get("profile_used", "?")
    missing  = meta.get("missing_keywords", [])
    warnings = meta.get("warnings", [])

    print(f"\n{SEP}")
    print("  📊  RAPPORT QUALITÉ CV")
    print(SEP)
    print(f"  🎯  Match Score Gemini  : {score_m}/100")
    print(f"  👤  Profil sélectionné  : {profile}")

    if missing:
        print(f"  ❌  Mots-clés manquants : {', '.join(missing)}")
    else:
        print("  ✅  Aucun mot-clé manquant détecté")

    if warnings:
        print("  ⚠️   Alertes :")
        for w in warnings:
            print(f"       • {w}")

    if audit:
        score_c = audit.get("score_conformite", "?")
        erreurs = audit.get("erreurs", [])
        recos   = audit.get("recommandations", [])

        print(f"\n  📋  Score conformité ATS : {score_c}/100")

        if erreurs:
            print("  🔴  Règles violées :")
            for e in erreurs:
                print(f"       • {e}")
        else:
            print("  ✅  Toutes les règles respectées")

        if recos:
            print("  💡  Recommandations :")
            for r in recos:
                print(f"       • {r}")

    print(f"{SEP}\n")


def save_rapport(
    company_slug: str,
    meta: dict,
    audit: dict,
    regenerated: bool,
    timestamp_str: str,
) -> str:
    """Sauvegarde le rapport qualité en JSON et retourne le nom du fichier."""
    score_final = audit.get("score_conformite", -1) if audit else -1
    rapport = {
        "timestamp": datetime.now().isoformat(),
        "entreprise": company_slug,
        "regeneration_effectuee": regenerated,
        "meta_gemini": meta,
        "audit": audit,
        "score_final": score_final,
    }
    rapports_dir = Path("rapports")
    rapports_dir.mkdir(exist_ok=True)
    filename = rapports_dir / f"meta_rapport_{timestamp_str}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(rapport, f, ensure_ascii=False, indent=2)
    print(f"📄 Rapport qualité sauvegardé : {filename}")
    return filename


def push_to_notion(company_name: str, job_title: str, job_url: str):
    token       = os.environ.get("NOTION_TOKEN")
    database_id = os.environ.get("NOTION_DATABASE_ID")
    if not token or not database_id:
        print("⚠️  NOTION_TOKEN ou NOTION_DATABASE_ID manquant dans .env — push ignoré.")
        return

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    data = {
        "parent": {"database_id": database_id},
        "properties": {
            "Entreprise": {"title": [{"text": {"content": company_name}}]},
            "Poste":      {"rich_text": [{"text": {"content": job_title}}]},
            "Lien Offre": {"url": job_url},
            "Statut":     {"select": {"name": "CV Généré"}},
            "Date":       {"date": {"start": datetime.now().strftime("%Y-%m-%d")}},
        },
    }
    response = requests.post(
        "https://api.notion.com/v1/pages", headers=headers, json=data
    )
    if response.status_code == 200:
        print(f"✅ Candidature ajoutée au tracker Notion : {company_name}")
    else:
        print(f"❌ Erreur Notion : {response.text}")


# ─────────────────────────────────────────────────────────────
#  Pipeline principal
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Génère un CV adapté à une offre d'emploi via IA."
    )
    parser.add_argument(
        "--job-file", required=True, help="Fichier .txt contenant l'offre d'emploi"
    )
    parser.add_argument(
        "--pdf", action="store_true", help="Génère aussi le PDF via Playwright"
    )
    args = parser.parse_args()

    if not os.path.exists(args.job_file):
        print(f"❌ Fichier introuvable : {args.job_file}")
        exit(1)

    with open(args.job_file, "r", encoding="utf-8") as f:
        job_text = f.read()

    company_slug  = Path(args.job_file).stem
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Résumé YAML source pour l'audit (profil devops par défaut)
    with open("cv-data.yaml", "r", encoding="utf-8") as f:
        master_yaml = yaml.safe_load(f)
    yaml_summary = (
        master_yaml.get("profiles", {}).get("devops", {}).get("summary", "")
    )

    # ── Étape 1 : Génération ───────────────────────────────────
    print(f"🤖 Génération du CV adapté pour : {company_slug} ...")
    cv_data = generate_tailored_cv(job_text)
    meta    = cv_data.get("meta", {})

    # ── Étape 2 : Audit ───────────────────────────────────────
    print("🔍 Audit de conformité en cours...")
    audit = audit_cv(cv_data, job_text, yaml_summary)

    # Vérification programmatique de la longueur du summary (fiable à 100%)
    def _check_summary_length(cv: dict, aud: dict) -> dict:
        """Ajoute/corrige le check summary_moins_200_chars dans l'audit."""
        summary = cv.get("profile", {}).get("summary", "")
        if len(summary) > 200:
            aud.setdefault("checks", {})["summary_moins_200_chars"] = False
            erreurs = aud.setdefault("erreurs", [])
            if "Summary trop long (>200 chars)" not in erreurs:
                erreurs.append("Summary trop long (>200 chars)")
            try:
                aud["score_conformite"] = max(0, int(aud.get("score_conformite", 100)) - 20)
            except (TypeError, ValueError):
                pass
        else:
            aud.setdefault("checks", {})["summary_moins_200_chars"] = True
        return aud

    audit = _check_summary_length(cv_data, audit)

    try:
        conformite_score = int(audit.get("score_conformite", 100))
    except (TypeError, ValueError):
        conformite_score = 100  # score illisible → on ne régénère pas

    # ── Étape 3 : Correction ou régénération si score < 80 ────
    # score == -1 = audit indisponible → pas de régénération
    regenerated = False

    def _truncate_summary(cv: dict) -> str:
        """Tronque le summary à la dernière phrase complète ≤ 200 chars."""
        summary = cv.get("profile", {}).get("summary", "")
        if len(summary) <= 200:
            return summary
        truncated = summary[:200]
        last_dot = truncated.rfind(".")
        return summary[:last_dot + 1] if last_dot > 0 else truncated.rstrip()

    if conformite_score != -1 and conformite_score < 80:
        erreurs = audit.get("erreurs", [])
        only_summary_too_long = (
            len(erreurs) == 1 and erreurs[0] == "Summary trop long (>200 chars)"
        )

        if only_summary_too_long:
            # Cas simple : tronquer le summary directement, pas de régénération
            original_len = len(cv_data["profile"]["summary"])
            cv_data["profile"]["summary"] = _truncate_summary(cv_data)
            new_len = len(cv_data["profile"]["summary"])
            print(
                f"✂️  Summary tronqué ({original_len} → {new_len} chars) "
                "— régénération évitée."
            )
            audit["checks"]["summary_moins_200_chars"] = True
            audit["erreurs"] = []
            audit["score_conformite"] = min(100, conformite_score + 20)
            conformite_score = audit["score_conformite"]
        else:
            # Cas général : score insuffisant → régénération complète
            print(
                f"⚠️  Score de conformité insuffisant ({conformite_score}/100). "
                "Régénération en cours..."
            )
            for err in erreurs:
                print(f"   • {err}")

            cv_data = generate_tailored_cv(job_text)
            meta    = cv_data.get("meta", {})
            regenerated = True

            print("🔍 Second audit de conformité...")
            audit = audit_cv(cv_data, job_text, yaml_summary)
            audit = _check_summary_length(cv_data, audit)

            try:
                conformite_score = int(audit.get("score_conformite", 100))
            except (TypeError, ValueError):
                conformite_score = 100

            if conformite_score != -1 and conformite_score < 80:
                print(
                    f"🔴 WARNING : Score encore insuffisant ({conformite_score}/100) "
                    "après régénération. CV généré mais vérification manuelle recommandée."
                )

    # ── Étape 4 : Affichage console + rapport JSON ─────────────
    display_meta(meta, audit)
    save_rapport(company_slug, meta, audit, regenerated, timestamp_str)

    # ── Étape 5 : Injection photo + rendu HTML ─────────────────
    cv_data["personal"]["photo"] = "photo.jpg"
    cv_data["personal"] = encode_photo(cv_data["personal"])

    env      = Environment(loader=FileSystemLoader("."))
    template = env.get_template("template.html")
    html_out = template.render(**cv_data)

    base_name = f"CV_Sebastien_Marle_{company_slug}"
    html_file = f"{base_name}.html"
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"✅ HTML généré : {html_file}")

    # ── Étape 6 : Export PDF (optionnel) ──────────────────────
    if args.pdf:
        pdf_file = f"{base_name}.pdf"
        print("⏳ Conversion PDF via Playwright...")
        export_pdf(html_file, pdf_file)
        print(f"✅ PDF généré : {pdf_file}")
    else:
        print("Astuce : ajoute --pdf pour générer le PDF automatiquement.")

    # Décommenter pour tracker la candidature dans Notion :
    # push_to_notion(company_slug, cv_data["profile"]["title"], "https://url-offre.com")
