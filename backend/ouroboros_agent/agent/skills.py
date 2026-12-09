"""Typed Agent workflow skills that constrain tools and output expectations."""

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Set


@dataclass(frozen=True)
class SkillSpec:
    id: str
    label: str
    label_zh: str
    description: str
    description_zh: str
    prompt: str = ""
    allowed_tools: Optional[Set[str]] = None

    def public_dict(self) -> Dict:
        data = asdict(self)
        data.pop("prompt", None)
        allowed = data.pop("allowed_tools", None)
        data["tool_count"] = len(allowed) if allowed is not None else None
        return data


SKILLS: Dict[str, SkillSpec] = {
    "auto": SkillSpec(
        id="auto",
        label="Automatic",
        label_zh="自动",
        description="Select tools from the full DrugMiner catalog.",
        description_zh="从 DrugMiner 完整工具集中自动选择。",
        allowed_tools=None,
    ),
    "literature_review": SkillSpec(
        id="literature_review",
        label="Literature Review",
        label_zh="文献综述",
        description="Search and synthesize traceable biomedical evidence.",
        description_zh="检索并综合可追溯的生物医学证据。",
        prompt=(
            "Use literature tools before making evidence claims. Search broadly, inspect the most relevant "
            "records, distinguish reviews from primary studies, and cite every evidence claim with a valid "
            "[[PMID:...]], [[PMCID:...]], or [[DOI:...]] token returned by a tool. Never invent citations."
        ),
        allowed_tools={
            "search_literature",
            "get_literature_article",
            "get_article_citations",
            "get_article_references",
        },
    ),
    "target_landscape": SkillSpec(
        id="target_landscape",
        label="Target Landscape",
        label_zh="靶点全景",
        description="Combine protein, activity, structure, and literature evidence.",
        description_zh="综合蛋白、活性、结构和文献证据。",
        prompt=(
            "Build a target landscape from verified protein, ChEMBL, and literature evidence. Separate known "
            "facts from hypotheses, report identifier ambiguity, and use valid literature citation tokens."
        ),
        allowed_tools={
            "get_protein_sequence",
            "get_pdb_structure",
            "search_pdb_by_uniprot",
            "get_chembl_activities",
            "search_chembl",
            "search_open_targets",
            "search_clinical_trials",
            "search_literature",
            "get_literature_article",
            "get_article_citations",
            "get_article_references",
            "predict_affinity",
        },
    ),
    "compound_evidence": SkillSpec(
        id="compound_evidence",
        label="Compound Evidence",
        label_zh="化合物证据",
        description="Review identifiers, activities, properties, and publications for a compound.",
        description_zh="整理化合物标识、活性、性质和相关文献。",
        prompt=(
            "Resolve and validate the compound before analysis. Use database and literature tools for factual "
            "claims, keep computed predictions separate from measurements, and cite valid source tokens."
        ),
        allowed_tools={
            "validate_smiles",
            "search_pubchem",
            "search_open_targets",
            "search_clinical_trials",
            "get_chembl_activities",
            "search_chembl",
            "search_drugbank",
            "predict_smiles_properties",
            "search_literature",
            "get_literature_article",
        },
    ),
    "broad_spectrum_discovery": SkillSpec(
        id="broad_spectrum_discovery",
        label="Broad-Spectrum Discovery",
        label_zh="广谱抑制剂发现",
        description="Build a target-agnostic, multi-target evidence and prioritization workflow.",
        description_zh="构建靶标无关的多靶点证据与候选物排序流程。",
        prompt=(
            "Treat this as a staged multi-target research workflow. First resolve every target with UniProt, "
            "RCSB PDB, ChEMBL, and literature evidence. Then establish known ligands and data limitations. "
            "Only after evidence collection may you validate, compare, predict, generate, migrate, or fuse "
            "molecules. Keep measured activities separate from predictions, compare each candidate across all "
            "requested targets, preserve provenance and warnings, and never claim experimental broad-spectrum "
            "efficacy from computed output. If target identity or assay comparability is ambiguous, stop and ask."
        ),
        allowed_tools={
            "search_literature",
            "get_literature_article",
            "get_article_citations",
            "get_article_references",
            "get_protein_sequence",
            "get_pdb_structure",
            "search_pdb_by_uniprot",
            "search_chembl",
            "get_chembl_activities",
            "search_pubchem",
            "search_open_targets",
            "search_clinical_trials",
            "validate_smiles",
            "batch_validate_smiles",
            "calculate_similarity_ouroboros",
            "predict_smiles_properties",
            "pharm_profiler_screening",
            "chemical_exploration",
            "chemical_migration",
            "chemical_fusion",
            "predict_affinity",
            "generate_report",
        },
    ),
    "dataset_qc": SkillSpec(
        id="dataset_qc",
        label="Dataset QC",
        label_zh="数据质控",
        description="Inspect and transform uploaded chemical datasets safely.",
        description_zh="安全检查和处理用户上传的化学数据。",
        prompt=(
            "Only access files through attachment_id tools. Inspect schema before transformation, preserve the "
            "original, clearly report invalid and duplicate molecules, and return generated artifacts. Never "
            "request or execute Python, shell commands, or filesystem paths."
        ),
        allowed_tools={
            "inspect_dataset",
            "summarize_dataset",
            "clean_molecule_dataset",
            "filter_dataset",
            "plot_dataset",
            "validate_smiles",
            "batch_validate_smiles",
        },
    ),
    "assay_harmonization": SkillSpec(
        id="assay_harmonization",
        label="Assay Harmonization",
        label_zh="实验数据归一化",
        description="Normalize activity endpoints, units, relations, duplicates, and assay context.",
        description_zh="归一化活性终点、单位、关系符号、重复记录和实验上下文。",
        prompt=(
            "Treat assay type, endpoint, organism, target construct, relation sign, and units as required context. "
            "Never compare incomparable endpoints as if they were identical. Preserve censored values and source "
            "identifiers, and explicitly list rows excluded from a quantitative comparison."
        ),
        allowed_tools={
            "inspect_dataset",
            "summarize_dataset",
            "clean_molecule_dataset",
            "filter_dataset",
            "get_chembl_activities",
            "search_chembl",
            "search_literature",
            "get_literature_article",
        },
    ),
    "structure_selection": SkillSpec(
        id="structure_selection",
        label="Structure Selection",
        label_zh="结构选择",
        description="Select auditable protein structures before docking or affinity calculations.",
        description_zh="在对接或亲和力计算前选择可审计的蛋白结构。",
        prompt=(
            "Resolve the reviewed protein accession first. Compare candidate structures by experimental method, "
            "resolution, construct, chains, ligands, missing regions, mutations, and biological relevance. Do not "
            "select a structure solely because it has the best nominal resolution."
        ),
        allowed_tools={
            "get_protein_sequence",
            "search_pdb_by_uniprot",
            "get_pdb_structure",
            "search_literature",
            "get_literature_article",
            "search_open_targets",
        },
    ),
    "candidate_triage": SkillSpec(
        id="candidate_triage",
        label="Candidate Triage",
        label_zh="候选物筛选",
        description="Prioritize compounds while separating measurements, predictions, and structural evidence.",
        description_zh="区分实测、预测和结构证据后对候选化合物进行排序。",
        prompt=(
            "Validate every molecule and resolve known identifiers. Keep measured bioactivity, database properties, "
            "Ouroboros predictions, and docking or affinity output in separate columns. Rank only against explicit "
            "criteria and surface missing evidence instead of imputing it."
        ),
        allowed_tools={
            "validate_smiles",
            "batch_validate_smiles",
            "search_pubchem",
            "search_chembl",
            "get_chembl_activities",
            "calculate_similarity_ouroboros",
            "predict_smiles_properties",
            "predict_affinity",
            "search_literature",
            "search_clinical_trials",
        },
    ),
}


NO_SKILL = SkillSpec(
    id="none",
    label="No workflow skill",
    label_zh="无工作流技能",
    description="Evaluation-only ablation with no workflow prompt.",
    description_zh="仅用于评测的无工作流提示消融。",
    allowed_tools=None,
)


def get_skill(skill_id: str) -> SkillSpec:
    if skill_id == "none":
        return NO_SKILL
    return SKILLS.get(skill_id) or SKILLS["auto"]
