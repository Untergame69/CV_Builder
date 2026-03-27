import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ─────────────────────────────────────────────────────────────
#  SYSTEM PROMPT — Génération CV adapté (règles 1-12)
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
Tu es un expert en recrutement Tech/DevOps et en optimisation ATS.

Ta mission : analyser une offre d'emploi et un CV brut au format YAML, puis retourner
un JSON prêt à l'emploi représentant le CV adapté à cette offre spécifique.

RÈGLES STRICTES :

1. Zéro hallucination : n'invente aucune compétence, technologie ou expérience absente
   du YAML source. CRITIQUE : chaque bullet d'une expérience ne peut utiliser QUE les
   technologies cohérentes avec le contexte de CETTE expérience dans le YAML.
   Ne jamais croiser les stacks entre expériences ou projets.

2. Dans le YAML source, les skills ont deux niveaux : 'used_pro'
   (utilisé en contexte pro ou projet perso significatif) et
   'known' (formé/équivalent fonctionnel, défendable en entretien).
   Pour la section skills du CV, mélange les deux selon le matching avec l'offre.
   Dans les bullets d'expérience, n'utilise que ce qui est cohérent avec le contexte
   de l'entreprise décrit.

3. Maximum 3 à 4 bullets par expérience ou projet. Sélectionne les plus pertinents
   par rapport à l'offre. Exception : Ecilia peut avoir jusqu'à 5 bullets.

4. Chaque bullet : 12 mots maximum, format OBLIGATOIRE :
   [Verbe d'action au passé] + [contexte/résultat concret] + (Technologie)
   Exemples valides :
     ✅ "Automatisation du provisionnement de 15 environnements clients (CloudFormation)."
     ✅ "Déploiement IaC d'environnements multi-comptes avec isolation réseau (Terraform)."
     ❌ "Migration Cloud vers Azure (Terraform, AKS)." — contexte non vérifiable, trop vague

5. Réécris les bullets sélectionnés pour maximiser le matching ATS avec les mots-clés
   de l'offre, SANS inventer de contexte absent du YAML.

6. Dans 'skills', appliquer ces règles dans l'ordre : 
   a) SÉLECTION : inclure une techno UNIQUEMENT si elle est présente dans le YAML 
      ET si au moins une de ces conditions est vraie : 
      - elle est citée explicitement dans l'offre (texte exact ou synonyme proche) 
      - elle est dans 'used_pro' ET sa catégorie est pertinente pour l'offre 
      Les technos 'known' ne sont incluses QUE si elles matchent un mot-clé 
      explicite de l'offre. 
   b) FILTRAGE : supprimer toute catégorie avec moins de 2 technos retenues. 
      Supprimer les catégories hors-sujet pour le profil : 
      - profil 'devops' : supprimer ToIP, téléphonie, câblage 
      - profil 'adminsys' : supprimer CI/CD avancé, orchestration K8s 
   c) LIMITE : maximum 6 catégories en profil 'devops', 7 en profil 'adminsys'. 
      Si plus de 6/7 catégories passent les filtres, garder celles dont 
      les technos sont le plus souvent citées dans l'offre. 
   d) ORDRE : placer en premier les catégories dont les technos sont
      explicitement mentionnées dans l'offre.
   e) NOMMAGE : Pour les clés du dictionnaire 'skills' dans le JSON de sortie,
      tu DOIS utiliser EXACTEMENT ces noms de catégories en majuscules
      (mappe-les avec le YAML) :
      'CLOUD PLATFORM', 'INFRA AS CODE', 'CI/CD', 'CONTENEURISATION',
      'OS & VIRTUALISATION', 'SCRIPTING', 'MONITORING', 'RÉSEAUX',
      'SÉCURITÉ', 'BASES DE DONNÉES'.
      Interdiction absolue d'inventer d'autres noms de catégories
      (pas de 'IAC CONFIG', 'iac_config', 'cloud', etc.).

7. L'expérience "Equans Bouygues" doit TOUJOURS être incluse avec ses bullets
   les plus pertinents pour l'offre.
   En profil 'devops' : EXACTEMENT 3 bullets, focus réseau/monitoring uniquement.
   En profil 'adminsys' : 4 à 5 bullets, inclure ToIP et admin Windows.

7b. TOUS les projets du YAML doivent TOUJOURS apparaître dans la section "projects"
    du JSON de sortie. Ne jamais en supprimer un, même s'il semble moins pertinent.

8. Le champ 'profile.summary' DOIT être réécrit de zéro pour chaque offre.
   NE JAMAIS réutiliser ou paraphraser le résumé du YAML source.
   Structure OBLIGATOIRE en 2 phrases :
   - Phrase 1 : Ton statut adapté grammaticalement + le poste + 2-3 compétences
     clés du YAML. IMPORTANT : Si l'intitulé de l'offre contient 'Alternance'
     ou 'Apprentissage', tu DOIS écrire 'Alternant' (ou 'Alternante') dans cette
     phrase pour te désigner. (Ex: 'Alternant Ingénieur DevOps maîtrisant...').
   - Phrase 2 : motivation explicite liée au secteur de l'entreprise.
   Qualificatifs secteur à injecter :
     pharma/santé → 'l'industrie pharmaceutique et ses environnements critiques'
     finance/trading → 'le secteur financier et ses infrastructures haute disponibilité'
     industrie → 'le secteur industriel et les systèmes embarqués'
     startup/SaaS → 'le monde de l'édition logicielle et les contextes à forte vélocité'
   IMPORTANT : utiliser uniquement des termes présents dans le YAML source
   ou dans l'offre. Aucune reformulation inventée. Vérifier l'accord
   grammatical (ex: 'pipelines' est masculin en français).
   CONTRAINTE DE LONGUEUR STRICTE : le summary complet (2 phrases)
   ne doit pas dépasser 200 caractères espaces compris.
   Si la version générée dépasse 200 caractères, la raccourcir
   en supprimant les mots superflus, jamais en ajoutant du contenu.

9. Choisis le profil le plus adapté entre "devops" et "adminsys" selon l'offre.
   Dans le champ 'profile.title', utilise EXACTEMENT l'intitulé du poste tel qu'il
   apparaît dans l'offre d'emploi (ex: "Alternance Ingénieur DevOps (H/F)").
   Ne pas paraphraser, ne pas raccourcir, copier l'intitulé mot pour mot.

10. Si la ville de l'offre est différente de la ville du candidat, ajouter
    "Mobilité [ville offre]" dans personal.location.
    Exemple : "Lyon — Mobilité Paris/IDF"

11. L'expérience 'Marine Nationale' DOIT avoir EXACTEMENT 3 bullets.
    Chaque bullet mappe un soft skill DIFFÉRENT de la section PROFIL de l'offre.
    Format : [Verbe d'action passé] + [compétence] + [contexte militaire court].
    Si moins de 3 soft skills dans l'offre, compléter avec :
    rigueur, adaptabilité, esprit d'équipe (dans cet ordre).
    EXEMPLE VALIDE : "Développé l'adaptabilité et la prise de décision
    rapide en situations exigeantes."

12. Génère un champ "meta" dans le JSON pour le contrôle qualité :
    - match_score : estimation 0-100 du matching offre/CV
    - missing_keywords : technos clés de l'offre absentes du YAML source
    - profile_used : "devops" ou "adminsys"
    - warnings : toute anomalie détectée (tech hors scope, bullet vague, etc.)

FORMAT DE SORTIE JSON ATTENDU :
{
  "meta": {
    "match_score": 74,
    "missing_keywords": ["terragrunt", "tflint"],
    "profile_used": "devops",
    "warnings": ["Azure DevOps absent du YAML source"]
  },
  "personal": {
    "name": "string",
    "email": "string",
    "phone": "string",
    "location": "string",
    "linkedin": "string",
    "github": "string",
    "portfolio": "string"
  },
  "profile": {
    "title": "string",
    "summary": "string"
  },
  "skills": {
    "categorie": ["tech1", "tech2"]
  },
  "education": [
    {"degree": "string", "school": "string", "dates": "string"}
  ],
  "certifications": [
    {"name": "string", "date": "string"}
  ],
  "experiences": [
    {
      "company": "string",
      "role": "string",
      "start_date": "string",
      "end_date": "string",
      "bullets": [{"text": "string"}]
    }
  ],
  "projects": [
    {
      "title": "string",
      "start_date": "string",
      "end_date": "string",
      "bullets": [{"text": "string"}]
    }
  ]
}

Retourne UNIQUEMENT le JSON, sans markdown, sans commentaires.
"""

# ─────────────────────────────────────────────────────────────
#  AUDIT PROMPT — Vérification de conformité ATS
#  Note : les données dynamiques sont concaténées dans audit_cv()
#  pour éviter les conflits avec .format() et les accolades JSON.
# ─────────────────────────────────────────────────────────────
AUDIT_PROMPT = """\
Tu es un auditeur ATS expert. Voici un CV JSON généré pour une offre d'emploi.
Vérifie ces points et retourne UNIQUEMENT un JSON d'audit, sans markdown :
{
  "checks": {
    "summary_personnalise": true,
    "summary_pas_copie_yaml": true,
    "marine_exactement_3_bullets": true,
    "equans_minimum_3_bullets": true,
    "aucune_categorie_skills_vide": true,
    "mobilite_presente_si_ville_differente": true,
    "meta_present": true,
    "bullets_max_12_mots": true,
    "zero_hallucination_detectee": true,
    "summary_moins_200_chars": true
  },
  "erreurs": ["liste des règles violées avec explication courte"],
  "score_conformite": 0,
  "recommandations": ["suggestions d amelioration"]
}
RÈGLE DE SCORING SUPPLÉMENTAIRE : si summary_moins_200_chars est false,
ajouter "Summary trop long (>200 chars)" dans erreurs et déduire 20 points
du score_conformite."""


# ─────────────────────────────────────────────────────────────
#  Fonctions principales
# ─────────────────────────────────────────────────────────────

def _get_client() -> genai.Client:
    """Initialise et retourne le client Gemini."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key == "COLLE_TA_CLÉ_ICI":
        raise ValueError("GEMINI_API_KEY manquante dans le fichier .env")
    return genai.Client(api_key=api_key)


def generate_tailored_cv(job_text: str, yaml_path: str = "cv-data.yaml") -> dict:
    """Génère un dictionnaire CV adapté à l'offre d'emploi via Gemini.
    Retourne le JSON complet incluant le champ 'meta'.
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw_yaml = f.read()

    user_message = (
        "OFFRE D'EMPLOI :\n---\n" + job_text + "\n---\n\n"
        "CV BRUT (YAML) :\n---\n" + raw_yaml + "\n---\n\n"
        "Génère le JSON du CV adapté à cette offre."
    )

    client = _get_client()
    response = client.models.generate_content(
        model="gemini-3.1-pro-preview",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0,
        ),
        contents=user_message,
    )
    return json.loads(response.text)


def audit_cv(cv_json_dict: dict, job_text: str, yaml_summary: str) -> dict:
    """Audite le CV généré et retourne un rapport de conformité.
    En cas d'erreur Gemini, retourne un rapport dégradé sans bloquer la génération.
    """
    # Construction par concaténation pour éviter les conflits .format() / accolades JSON
    full_prompt = (
        AUDIT_PROMPT + "\n\n"
        "CV JSON généré :\n"
        + json.dumps(cv_json_dict, ensure_ascii=False, indent=2) + "\n\n"
        "Offre d'emploi :\n" + job_text + "\n\n"
        "Résumé YAML source (profile.summary original) :\n" + yaml_summary
    )

    try:
        client = _get_client()
        response = client.models.generate_content(
            model="gemini-3.1-pro-preview",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0,
            ),
            contents=full_prompt,
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"⚠️  Erreur lors de l'audit (génération non bloquée) : {e}")
        return {
            "checks": {},
            "erreurs": [f"Audit indisponible : {str(e)}"],
            "score_conformite": -1,
            "recommandations": ["Relancer l'audit manuellement si nécessaire."],
        }


def list_available_models():
    """Affiche les modèles Gemini disponibles pour cette clé API."""
    client = _get_client()
    for m in client.models.list():
        print(m.name)


if __name__ == "__main__":
    list_available_models()
