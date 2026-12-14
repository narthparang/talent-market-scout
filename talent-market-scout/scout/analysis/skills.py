"""Skill extraction and normalisation.

The assignment asks for skills counted once per posting with spelling variants
merged ("Postgres" and "PostgreSQL" are one skill). Two mechanisms do that:

* a curated vocabulary maps every alias to one canonical name, so the merge is a
  lookup rather than a fuzzy guess;
* matching uses word-ish boundaries so "excel" does not fire inside "excellent"
  and "C++" is matched literally.

The vocabulary is deliberately small and curated. A bigger, noisier list would
inflate counts and make the brief less defensible.
"""
from __future__ import annotations

import re

SKILL_VOCAB: dict[str, list[str]] = {
    # data
    "SQL": ["sql"],
    "Python": ["python"],
    "R": [],  # too ambiguous to match safely, kept out on purpose
    "Excel": ["excel", "ms excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "power-bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker"],
    "dbt": ["dbt"],
    "Airflow": ["airflow", "apache airflow"],
    "Spark": ["spark", "pyspark", "apache spark"],
    "Kafka": ["kafka"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "big query"],
    "Redshift": ["redshift"],
    "Databricks": ["databricks"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Statistics": ["statistics", "statistical modelling", "statistical modeling"],
    "A/B Testing": ["a/b testing", "ab testing", "a/b test", "split testing"],
    "Data Modelling": ["data modelling", "data modeling", "dimensional model"],
    "ETL": ["etl", "elt", "data pipelines", "data pipeline"],
    "Data Visualisation": ["data visualisation", "data visualization"],
    # databases
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    # engineering
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "Java": ["java"],
    "Go": ["golang", "go lang"],
    "Rust": ["rust"],
    "C++": ["c++"],
    "C#": ["c#", "csharp", ".net"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "REST APIs": ["rest api", "restful", "rest apis"],
    "GraphQL": ["graphql"],
    "Microservices": ["microservices", "micro-services"],
    "Distributed Systems": ["distributed systems", "distributed system"],
    "System Design": ["system design", "systems design"],
    "APIs": ["api", "apis", "api design"],
    "gRPC": ["grpc"],
    "Next.js": ["next.js", "nextjs"],
    "Vue": ["vue.js", "vuejs", "vue"],
    "Angular": ["angular"],
    "Rails": ["ruby on rails", "rails"],
    "Scala": ["scala"],
    "Elixir": ["elixir"],
    "Bash": ["bash", "shell scripting"],
    "Testing": ["unit tests", "unit testing", "test automation", "pytest", "jest"],
    "Observability": ["observability", "prometheus", "grafana", "datadog"],
    "Docker": ["docker", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "AWS": ["aws", "amazon web services"],
    "GCP": ["gcp", "google cloud"],
    "Azure": ["azure"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "jenkins", "github actions"],
    "Linux": ["linux", "unix"],
    "Git": ["git", "github", "gitlab"],
    # AI / ML
    "Machine Learning": ["machine learning", "ml models", "ml model"],
    "Deep Learning": ["deep learning"],
    "PyTorch": ["pytorch"],
    "TensorFlow": ["tensorflow"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision"],
    "LLMs": ["llm", "llms", "large language model", "large language models"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented"],
    "Prompt Engineering": ["prompt engineering", "prompt design"],
    "Vector Databases": ["vector database", "vector databases", "pgvector", "pinecone", "weaviate"],
    # product / process / design
    "Agile": ["agile"],
    "Scrum": ["scrum"],
    "Jira": ["jira"],
    "Figma": ["figma"],
    "Salesforce": ["salesforce"],
    "SAP": ["sap"],
    "Stakeholder Management": ["stakeholder management", "stakeholder communication"],
    "Product Analytics": ["product analytics", "amplitude", "mixpanel"],
    "SEO": ["seo", "search engine optimisation", "search engine optimization"],
    "HTML/CSS": ["html", "css"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Android": ["android"],
    "iOS": ["ios"],
}


def _compile(aliases: list[str]) -> re.Pattern[str] | None:
    if not aliases:
        return None
    parts = [
        rf"(?<![a-z0-9+#.]){re.escape(a)}(?![a-z0-9+#])"
        for a in sorted(aliases, key=len, reverse=True)
    ]
    return re.compile("|".join(parts), re.IGNORECASE)


_PATTERNS: dict[str, re.Pattern[str]] = {
    canon: pat for canon, aliases in SKILL_VOCAB.items() if (pat := _compile(aliases))
}

MAX_DESCRIPTION_CHARS = 4000


def extract_skills(*texts: str, tags: list[str] | None = None) -> list[str]:
    """Return canonical skills found in the given texts, each once."""
    blob = " ".join(t for t in texts if t)[:MAX_DESCRIPTION_CHARS]
    if tags:
        blob = blob + " " + " ".join(tags)
    found = [canon for canon, pat in _PATTERNS.items() if pat.search(blob)]
    return sorted(found)


def variants_for(canonical: str) -> list[str]:
    return SKILL_VOCAB.get(canonical, [])


def normalise_one(raw: str) -> str | None:
    """Map a free-text skill label from the model back onto the vocabulary."""
    text = (raw or "").strip()
    if not text:
        return None
    for canon, aliases in SKILL_VOCAB.items():
        for alias in [canon.lower(), *aliases]:
            if text.lower() == alias:
                return canon
    for canon, pat in _PATTERNS.items():
        if pat.search(text):
            return canon
    return text.title()  # keep it, but as its own bucket
