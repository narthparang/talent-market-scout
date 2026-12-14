from scout.analysis.skills import extract_skills, normalise_one


def test_variants_merge_to_one_skill():
    found = extract_skills("We use Postgres, and some teams run PostgreSQL 16.")
    assert found.count("PostgreSQL") == 1


def test_counted_once_per_posting():
    found = extract_skills("Python, python, PYTHON everywhere")
    assert found.count("Python") == 1


def test_no_substring_false_positives():
    assert "Excel" not in extract_skills("Excellent communication and excellent judgement")
    assert extract_skills("Advanced Excel modelling") == ["Excel"]


def test_symbol_languages():
    assert "C++" in extract_skills("C++ and C# services")
    assert "Node.js" in extract_skills("Node.js backend")


def test_soft_boilerplate_ignored():
    assert extract_skills("Great benefits, free lunch, 401k") == []


def test_normalise_one_maps_aliases():
    assert normalise_one("k8s") == "Kubernetes"
    assert normalise_one("powerbi") == "Power BI"
