"""
OpenAI/Claude compatible function calling tool definitions.

These tool definitions follow the OpenAI function calling format,
which is also compatible with Claude's tool use API.
"""

from typing import List, Dict, Any, Optional
import json


# =============================================================================
# Tool Definitions (OpenAI Function Calling Format)
# =============================================================================

OUROBOROS_TOOLS: List[Dict[str, Any]] = [
    # -------------------------------------------------------------------------
    # Utility Tools
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "validate_smiles",
            "description": "Validate a SMILES string and get molecular information including canonical SMILES, molecular weight, and atom count. Use this to check if a molecule representation is valid before other operations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "The SMILES string to validate, e.g., 'CCO' for ethanol or 'c1ccccc1' for benzene"
                    }
                },
                "required": ["smiles"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "batch_validate_smiles",
            "description": "Validate multiple SMILES strings at once. Returns validity status for each molecule.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of SMILES strings to validate"
                    }
                },
                "required": ["smiles_list"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "partition_dataset",
            "description": "Split a molecular dataset into train/validation/test sets using scaffold-based or fingerprint clustering methods. This ensures proper evaluation by preventing data leakage between similar molecules.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_path": {
                        "type": "string",
                        "description": "Path to the input CSV file containing molecules"
                    },
                    "output_prefix": {
                        "type": "string",
                        "description": "Prefix for output filenames (e.g., 'my_dataset_skeleton')"
                    },
                    "smiles_column": {
                        "type": "string",
                        "description": "Name of the column containing SMILES strings",
                        "default": "SMILES"
                    },
                    "label_column": {
                        "type": "string",
                        "description": "Name of the column containing labels/target values",
                        "default": "Label"
                    },
                    "test_ratio": {
                        "type": "number",
                        "description": "Fraction of data for test set (0.1-0.5)",
                        "default": 0.3
                    },
                    "valid_ratio": {
                        "type": "number",
                        "description": "Fraction of training data for validation (0.05-0.3)",
                        "default": 0.1
                    },
                    "method": {
                        "type": "string",
                        "enum": ["skeleton", "CombineFP", "MACCS", "ECFP4"],
                        "description": "Splitting method: 'skeleton' (molecular skeleton), 'CombineFP' (combined fingerprints), 'MACCS', or 'ECFP4'",
                        "default": "skeleton"
                    }
                },
                "required": ["dataset_path", "output_prefix"]
            }
        }
    },
    
    # -------------------------------------------------------------------------
    # Similarity Calculation Tools
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "calculate_similarity",
            "description": "Calculate molecular similarity between two molecules using molecular fingerprints (Tanimoto similarity). ALWAYS use this tool when asked about molecular similarity, structural similarity, or comparing two molecules. Returns similarity score between 0 and 1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles1": {
                        "type": "string",
                        "description": "SMILES string of the first molecule"
                    },
                    "smiles2": {
                        "type": "string",
                        "description": "SMILES string of the second molecule"
                    }
                },
                "required": ["smiles1", "smiles2"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_similarity_ouroboros",
            "description": "Calculate deep learning-based molecular similarity using Ouroboros neural encoding. More accurate for pharmacological similarity than fingerprint methods. Use when comparing functional/activity similarity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles1": {
                        "type": "string",
                        "description": "SMILES string of the first molecule"
                    },
                    "smiles2": {
                        "type": "string",
                        "description": "SMILES string of the second molecule"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model to use",
                        "default": "Ouroboros_M1c"
                    }
                },
                "required": ["smiles1", "smiles2"]
            }
        }
    },
    
    # -------------------------------------------------------------------------
    # Virtual Screening Tools
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "pharm_profiler_screening",
            "description": "Perform ligand-based virtual screening using Ouroboros molecular encoding. Search for molecules with similar pharmacological profiles in compound libraries. Can be used for hit identification or target prediction.",
            "parameters": {
                "type": "object",
                "properties": {
                    "compound_library_path": {
                        "type": "string",
                        "description": "Path to CSV file containing the compound library to screen"
                    },
                    "profile_path": {
                        "type": "string",
                        "description": "Path to CSV file with reference molecules defining the pharmacological profile. Should have SMILES and Label/Target columns."
                    },
                    "job_name": {
                        "type": "string",
                        "description": "Name for this screening job",
                        "default": "virtual_screening"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model to use",
                        "default": "Ouroboros_M1c"
                    },
                    "smiles_column": {
                        "type": "string",
                        "description": "Name of SMILES column in both files",
                        "default": "SMILES"
                    },
                    "label_column": {
                        "type": "string",
                        "description": "Column name for labels/targets in profile file",
                        "default": "Target"
                    },
                    "probe_cluster": {
                        "type": "boolean",
                        "description": "Whether to cluster probes with same target (recommended: true)",
                        "default": True
                    },
                    "flooding": {
                        "type": "number",
                        "description": "Similarity threshold (0.0-1.0). Higher values are more stringent.",
                        "default": 0.5
                    },
                    "keep_top": {
                        "type": "integer",
                        "description": "Number of top-scoring compounds to return",
                        "default": 1000
                    }
                },
                "required": ["compound_library_path", "profile_path"]
            }
        }
    },
    
    # -------------------------------------------------------------------------
    # Property Modeling Tools
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "train_property_model",
            "description": "Train a QSAR/ADMET property prediction model using Ouroboros molecular representations. Supports both regression and classification tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_prefix": {
                        "type": "string",
                        "description": "Path prefix for train/valid/test CSV files. Files should be named {prefix}_scaffold_train.csv, etc."
                    },
                    "predictor_name": {
                        "type": "string",
                        "description": "Name for the trained predictor (e.g., 'Solubility', 'hERG_toxicity')"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model to use as encoder",
                        "default": "Ouroboros_M1c"
                    },
                    "smiles_column": {
                        "type": "string",
                        "description": "Name of SMILES column",
                        "default": "SMILES"
                    },
                    "label_column": {
                        "type": "string",
                        "description": "Name of label column",
                        "default": "Label"
                    },
                    "metric": {
                        "type": "string",
                        "enum": ["SPEARMANR", "RMSE", "AUC", "ACC"],
                        "description": "Validation metric: SPEARMANR/RMSE for regression, AUC/ACC for classification",
                        "default": "SPEARMANR"
                    }
                },
                "required": ["dataset_prefix", "predictor_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "predict_smiles_properties",
            "description": "Predict molecular properties for one or more SMILES strings directly (no file needed). Use this for quick property predictions on a few molecules. Available properties: Caco2 (permeability), Solubility, Lipophilicity, SA (synthetic accessibility).",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of SMILES strings to predict properties for. Example: ['CC(=O)Oc1ccccc1C(=O)O', 'CC(C)Cc1ccc(C(C)C(=O)O)cc1']"
                    },
                    "properties": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of property names to predict. Options: 'Caco2', 'Solubility', 'Lipophilicity', 'SA'. If not specified, predicts all available properties."
                    }
                },
                "required": ["smiles_list"]
            }
        }
    },
    {
        "type": "function", 
        "function": {
            "name": "predict_properties",
            "description": "Predict molecular properties for a dataset file using trained Ouroboros predictors. Use predict_smiles_properties for quick predictions on a few molecules without needing a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_path": {
                        "type": "string",
                        "description": "Path to CSV file with molecules to predict"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model directory containing predictors",
                        "default": "Ouroboros_M1c"
                    },
                    "smiles_column": {
                        "type": "string",
                        "description": "Name of SMILES column",
                        "default": "SMILES"
                    },
                    "properties": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of property names to predict. If not specified, uses all available predictors."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Path to save predictions. Auto-generated if not specified."
                    }
                },
                "required": ["dataset_path"]
            }
        }
    },
    
    # -------------------------------------------------------------------------
    # Molecular Generation Tools
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "check_molecule_reconstruction",
            "description": "Check if Ouroboros can reconstruct a molecule from its encoding. Use this before generation to verify the molecule is well-represented. Similarity > 0.9 is excellent, < 0.8 suggests caution.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "SMILES string of the molecule to check"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model to use",
                        "default": "Ouroboros_M1c"
                    },
                    "job_name": {
                        "type": "string",
                        "description": "Name for this job",
                        "default": "check"
                    }
                },
                "required": ["smiles"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "chemical_exploration",
            "description": "Explore chemical space from a starting molecule to generate novel analogs. Supports scaffold hopping (diverse structures with similar activity) and property optimization. NOTE: This is a computationally intensive task. For quick tests, use default parameters. For production, increase replica_num and steps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_smiles": {
                        "type": "string",
                        "description": "SMILES of the starting molecule"
                    },
                    "job_name": {
                        "type": "string",
                        "description": "Name for this exploration job",
                        "default": "exploration"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model to use",
                        "default": "Ouroboros_M1c"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["scaffold_hopping", "directional_optimization", "directional_scaffold_hopping", "stochastic_propagation"],
                        "description": "Exploration mode: 'scaffold_hopping' (diverse structures), 'directional_optimization' (optimize properties), 'directional_scaffold_hopping' (both), 'stochastic_propagation' (random walk)",
                        "default": "scaffold_hopping"
                    },
                    "navigator_properties": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Property names to optimize (for directional modes). Properties will be maximized."
                    },
                    "replica_num": {
                        "type": "integer",
                        "description": "Number of parallel exploration trajectories (1-50, more = more diverse but slower). Default 3 for quick results, use 10-20 for production.",
                        "default": 3
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Number of optimization steps per trajectory (100-600). Default 200 for quick results, use 400-600 for better quality.",
                        "default": 200
                    },
                    "temperature": {
                        "type": "number",
                        "description": "Sampling temperature (0.2-0.8). Higher = more diverse",
                        "default": 0.6
                    }
                },
                "required": ["start_smiles"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "chemical_migration",
            "description": "Generate molecules along a path from a starting molecule towards a reference/target molecule. Useful for understanding structure-activity relationships and creating hybrid molecules.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_smiles": {
                        "type": "string",
                        "description": "SMILES of the reference/target molecule to migrate towards"
                    },
                    "start_smiles": {
                        "type": "string",
                        "description": "SMILES of the starting molecule. If not provided, starts from encoding space center."
                    },
                    "job_name": {
                        "type": "string",
                        "description": "Name for this migration job",
                        "default": "migration"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model to use",
                        "default": "Ouroboros_M1c"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["migration", "restricted_migration"],
                        "description": "'migration' (direct path) or 'restricted_migration' (with property constraints)",
                        "default": "migration"
                    },
                    "navigator_properties": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Properties to maintain during restricted migration"
                    },
                    "replica_num": {
                        "type": "integer",
                        "description": "Number of parallel trajectories",
                        "default": 10
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Number of migration steps",
                        "default": 600
                    }
                },
                "required": ["ref_smiles"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "chemical_fusion",
            "description": "Fuse molecules from two different target groups to create chimeric molecules with dual activity. Useful for designing multi-target drugs or combining beneficial properties.",
            "parameters": {
                "type": "object",
                "properties": {
                    "probe_dataset_path": {
                        "type": "string",
                        "description": "Path to CSV file with probe molecules. Must have SMILES, Target, and ID columns."
                    },
                    "fusion_targets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Two target names to fuse, e.g., ['AURKA', 'PI3Kg']"
                    },
                    "job_name": {
                        "type": "string",
                        "description": "Name for this fusion job",
                        "default": "fusion"
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Ouroboros model to use",
                        "default": "Ouroboros_M1c"
                    },
                    "smiles_column": {
                        "type": "string",
                        "description": "SMILES column name",
                        "default": "SMILES"
                    },
                    "target_column": {
                        "type": "string",
                        "description": "Target column name",
                        "default": "Target"
                    },
                    "predictor_constraints": {
                        "type": "object",
                        "description": "Property constraints as {property_name: target_value}"
                    },
                    "fusion_temperature": {
                        "type": "number",
                        "description": "Fusion sampling temperature",
                        "default": 0.6
                    }
                },
                "required": ["probe_dataset_path", "fusion_targets"]
            }
        }
    },
    
    # -------------------------------------------------------------------------
    # Report Generation Tools
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "Generate a structured experiment report in Markdown format. Use this after completing analysis to summarize results. The report includes validation results, similarity analysis, property predictions, and generation summaries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Report title"
                    },
                    "results": {
                        "type": "object",
                        "description": "Dictionary of results by category (validation, similarity, properties, generation, screening)"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional path to save the report (e.g., 'reports/my_experiment.md')"
                    },
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "html"],
                        "description": "Output format",
                        "default": "markdown"
                    }
                },
                "required": ["title", "results"]
            }
        }
    },
    
    # -------------------------------------------------------------------------
    # Affinity Prediction Tools (Boltz2)
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "predict_affinity",
            "description": "Predict binding affinity between a protein and ligand using Boltz2 deep learning model. Returns predicted pKd/pIC50 value and confidence score. Use this to evaluate if a molecule can bind to a target protein.",
            "parameters": {
                "type": "object",
                "properties": {
                    "protein_sequence": {
                        "type": "string",
                        "description": "Amino acid sequence of the target protein (e.g., 'MKFLILLFNILCLFPV...')"
                    },
                    "ligand_smiles": {
                        "type": "string",
                        "description": "SMILES string of the ligand molecule"
                    },
                    "use_msa_server": {
                        "type": "boolean",
                        "description": "Whether to use MSA server for better accuracy (slower)",
                        "default": False
                    }
                },
                "required": ["protein_sequence", "ligand_smiles"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "batch_predict_affinity",
            "description": "Predict binding affinity for multiple ligands against a single protein target. Use this for virtual screening to rank compounds by predicted binding affinity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "protein_sequence": {
                        "type": "string",
                        "description": "Amino acid sequence of the target protein"
                    },
                    "ligand_smiles_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of SMILES strings to screen"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Return top K compounds by affinity",
                        "default": 10
                    }
                },
                "required": ["protein_sequence", "ligand_smiles_list"]
            }
        }
    },
    
    # -------------------------------------------------------------------------
    # Database Search Tools
    # -------------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "search_chembl",
            "description": "Search ChEMBL database for compounds with known activity against a target. Returns SMILES, activity values, and assay information. Use this to find reference compounds for a drug target.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_name": {
                        "type": "string",
                        "description": "Name of the target (e.g., 'SARS-CoV-2 main protease', 'EGFR', 'CDK2')"
                    },
                    "activity_type": {
                        "type": "string",
                        "enum": ["IC50", "Ki", "Kd", "EC50"],
                        "description": "Type of activity to filter by",
                        "default": "IC50"
                    },
                    "max_activity_value": {
                        "type": "number",
                        "description": "Maximum activity value in nM (e.g., 1000 for 1 µM)",
                        "default": 10000
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of compounds to return",
                        "default": 50
                    }
                },
                "required": ["target_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_pubchem",
            "description": "Search PubChem database for compound information by name or SMILES. Returns compound details, synonyms, and basic properties.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Compound name, CID, or SMILES to search"
                    },
                    "search_type": {
                        "type": "string",
                        "enum": ["name", "smiles", "cid"],
                        "description": "Type of search query",
                        "default": "name"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_protein_sequence",
            "description": "Retrieve protein sequence from UniProt database by gene name or UniProt ID. Use this to get the sequence needed for affinity prediction.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Gene name (e.g., 'EGFR', 'ACE2') or UniProt ID (e.g., 'P00533')"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_drugbank",
            "description": "Search DrugBank for approved drugs and their targets. Returns drug information including mechanism of action and known targets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Drug name or target name to search"
                    },
                    "search_by": {
                        "type": "string",
                        "enum": ["drug", "target"],
                        "description": "Search by drug name or target",
                        "default": "drug"
                    }
                },
                "required": ["query"]
            }
        }
    },
    # Result file reading
    {
        "type": "function",
        "function": {
            "name": "read_generation_results",
            "description": "Read the results from a molecular generation job. Use this after running chemical_exploration, chemical_migration, or chemical_fusion to get the generated SMILES and their properties. Returns the top molecules from the generation results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_name": {
                        "type": "string",
                        "description": "Name of the generation job (the job_name used in the generation tool)"
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "Number of top molecules to return (default: 10)",
                        "default": 10
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["similarity", "novelty", "druglikeness"],
                        "description": "How to sort/rank the results",
                        "default": "similarity"
                    }
                },
                "required": ["job_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_generation_jobs",
            "description": "List all available molecular generation job results in the workspace. Use this to see what generation jobs have been run and their result files.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


def get_openai_tools() -> List[Dict[str, Any]]:
    """
    Get all Ouroboros tools in OpenAI function calling format.
    
    Returns:
        List of tool definitions compatible with OpenAI/Claude APIs.
    
    Example:
        >>> from openai import OpenAI
        >>> client = OpenAI()
        >>> tools = get_openai_tools()
        >>> response = client.chat.completions.create(
        ...     model="gpt-4",
        ...     messages=[{"role": "user", "content": "Validate this SMILES: CCO"}],
        ...     tools=tools
        ... )
    """
    from ouroboros_agent.tools.registry import register_all_tools
    from ouroboros_agent.tools.tooling import get_registered_openai_tools

    register_all_tools()
    return get_registered_openai_tools()


def get_tool_by_name(name: str) -> Optional[Dict[str, Any]]:
    """
    Get a specific tool definition by name.
    
    Args:
        name: The function name of the tool.
    
    Returns:
        Tool definition dict or None if not found.
    """
    for tool in get_openai_tools():
        if tool["function"]["name"] == name:
            return tool
    return None


def get_tools_json() -> str:
    """
    Get tools as formatted JSON string.
    
    Returns:
        JSON string of all tools.
    """
    return json.dumps(get_openai_tools(), indent=2)


def get_anthropic_tools() -> List[Dict[str, Any]]:
    """
    Get tools in Anthropic/Claude format.
    
    Claude uses a slightly different format without the 'type' wrapper.
    
    Returns:
        List of tool definitions for Claude API.
    """
    return [
        {
            "name": tool["function"]["name"],
            "description": tool["function"]["description"],
            "input_schema": tool["function"]["parameters"]
        }
        for tool in get_openai_tools()
    ]
