"""
Database search functionality for drug discovery.

Provides interfaces to ChEMBL, PubChem, UniProt, and DrugBank databases.
"""

import logging
from typing import Dict, List, Optional, Any
import requests
from functools import lru_cache

logger = logging.getLogger(__name__)


# =============================================================================
# ChEMBL Database Search
# =============================================================================

def search_chembl(
    target_name: str,
    activity_type: str = "IC50",
    max_activity_value: float = 10000,
    limit: int = 50
) -> Dict[str, Any]:
    """
    Search ChEMBL database for compounds with known activity against a target.
    
    Args:
        target_name: Name of the target (e.g., 'SARS-CoV-2 main protease')
        activity_type: Type of activity (IC50, Ki, Kd, EC50)
        max_activity_value: Maximum activity value in nM
        limit: Maximum number of compounds to return
    
    Returns:
        Dict with compounds list and metadata
    """
    try:
        # Search for target first
        target_url = "https://www.ebi.ac.uk/chembl/api/data/target/search"
        target_params = {
            "q": target_name,
            "format": "json",
            "limit": 5
        }
        
        target_response = requests.get(target_url, params=target_params, timeout=30)
        
        if target_response.status_code != 200:
            return {
                "status": "error",
                "message": f"ChEMBL target search failed: {target_response.status_code}",
                "compounds": []
            }
        
        target_data = target_response.json()
        targets = target_data.get("targets", [])
        
        if not targets:
            return {
                "status": "not_found",
                "message": f"No targets found for '{target_name}'",
                "compounds": [],
                "suggestions": [
                    "Try a more specific target name",
                    "Use the official gene symbol (e.g., 'EGFR' instead of 'EGF receptor')",
                    "Check spelling"
                ]
            }
        
        # Get the first matching target
        target = targets[0]
        target_chembl_id = target.get("target_chembl_id")
        target_pref_name = target.get("pref_name", target_name)
        
        # Search for bioactivity data
        activity_url = "https://www.ebi.ac.uk/chembl/api/data/activity"
        activity_params = {
            "target_chembl_id": target_chembl_id,
            "standard_type": activity_type,
            "standard_value__lte": max_activity_value,
            "format": "json",
            "limit": limit,
            "order_by": "standard_value"
        }
        
        activity_response = requests.get(activity_url, params=activity_params, timeout=60)
        
        if activity_response.status_code != 200:
            return {
                "status": "error",
                "message": f"ChEMBL activity search failed: {activity_response.status_code}",
                "target": target_pref_name,
                "compounds": []
            }
        
        activity_data = activity_response.json()
        activities = activity_data.get("activities", [])
        
        # Process compounds
        compounds = []
        seen_smiles = set()
        
        for act in activities:
            smiles = act.get("canonical_smiles")
            if smiles and smiles not in seen_smiles:
                seen_smiles.add(smiles)
                compounds.append({
                    "smiles": smiles,
                    "chembl_id": act.get("molecule_chembl_id"),
                    "activity_type": act.get("standard_type"),
                    "activity_value": act.get("standard_value"),
                    "activity_units": act.get("standard_units"),
                    "assay_description": act.get("assay_description", "")[:200]
                })
        
        return {
            "status": "success",
            "target": target_pref_name,
            "target_chembl_id": target_chembl_id,
            "activity_type": activity_type,
            "num_compounds": len(compounds),
            "compounds": compounds,
            "message": f"Found {len(compounds)} compounds with {activity_type} <= {max_activity_value} nM against {target_pref_name}"
        }
        
    except requests.Timeout:
        return {
            "status": "error",
            "message": "ChEMBL request timed out. The server may be busy.",
            "compounds": []
        }
    except Exception as e:
        logger.error(f"ChEMBL search error: {e}")
        return {
            "status": "error",
            "message": f"ChEMBL search failed: {str(e)}",
            "compounds": []
        }


# =============================================================================
# PubChem Database Search
# =============================================================================

def search_pubchem(
    query: str,
    search_type: str = "name"
) -> Dict[str, Any]:
    """
    Search PubChem database for compound information.
    
    Args:
        query: Compound name, CID, or SMILES to search
        search_type: Type of search (name, smiles, cid)
    
    Returns:
        Dict with compound information
    """
    try:
        base_url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
        
        # Determine search endpoint
        if search_type == "name":
            url = f"{base_url}/compound/name/{query}/JSON"
        elif search_type == "smiles":
            url = f"{base_url}/compound/smiles/{query}/JSON"
        elif search_type == "cid":
            url = f"{base_url}/compound/cid/{query}/JSON"
        else:
            return {"status": "error", "message": f"Unknown search type: {search_type}"}
        
        response = requests.get(url, timeout=30)
        
        if response.status_code == 404:
            return {
                "status": "not_found",
                "message": f"No compound found for '{query}'",
                "query": query
            }
        
        if response.status_code != 200:
            return {
                "status": "error",
                "message": f"PubChem request failed: {response.status_code}"
            }
        
        data = response.json()
        compounds = data.get("PC_Compounds", [])
        
        if not compounds:
            return {
                "status": "not_found",
                "message": f"No compound found for '{query}'"
            }
        
        # Extract compound info
        compound = compounds[0]
        cid = compound.get("id", {}).get("id", {}).get("cid")
        
        # Get properties
        props = {}
        for prop in compound.get("props", []):
            label = prop.get("urn", {}).get("label", "")
            name = prop.get("urn", {}).get("name", "")
            value = prop.get("value", {})
            
            if label == "SMILES" and name == "Canonical":
                props["canonical_smiles"] = value.get("sval")
            elif label == "InChI":
                props["inchi"] = value.get("sval")
            elif label == "Molecular Weight":
                props["molecular_weight"] = value.get("fval")
            elif label == "Molecular Formula":
                props["molecular_formula"] = value.get("sval")
            elif label == "IUPAC Name" and name == "Preferred":
                props["iupac_name"] = value.get("sval")
        
        return {
            "status": "success",
            "cid": cid,
            "query": query,
            **props,
            "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"
        }
        
    except requests.Timeout:
        return {"status": "error", "message": "PubChem request timed out"}
    except Exception as e:
        logger.error(f"PubChem search error: {e}")
        return {"status": "error", "message": f"PubChem search failed: {str(e)}"}


# =============================================================================
# UniProt Database Search
# =============================================================================

def get_protein_sequence(query: str) -> Dict[str, Any]:
    """
    Retrieve protein sequence from UniProt database.
    
    Args:
        query: Gene name (e.g., 'EGFR'), UniProt ID (e.g., 'P00533'), 
               or protein name (e.g., 'SARS-CoV-2 main protease')
    
    Returns:
        Dict with protein information and sequence
    """
    try:
        # Clean up the query
        query = query.strip()
        
        # Known mappings for common drug targets
        KNOWN_TARGETS = {
            "sars-cov-2 mpro": "P0DTD1",
            "sars-cov-2 main protease": "P0DTD1", 
            "3clpro": "P0DTD1",
            "mpro": "P0DTD1",
            "covid-19 protease": "P0DTD1",
            "sars-cov-2 3cl protease": "P0DTD1",
            "egfr": "P00533",
            "her2": "P04626",
            "erbb2": "P04626",
            "braf": "P15056",
            "kras": "P01116",
            "bcr-abl": "P00519",
            "abl1": "P00519",
            "jak2": "O60674",
            "alk": "Q9UM73",
            "vegfr2": "P35968",
            "kdr": "P35968",
            "ace2": "Q9BYF1",
        }
        
        # Check if query matches a known target
        query_lower = query.lower().strip()
        if query_lower in KNOWN_TARGETS:
            query = KNOWN_TARGETS[query_lower]
            logger.info(f"Mapped '{query_lower}' to UniProt ID: {query}")
        
        # Build appropriate query based on input type
        # Check if it looks like a UniProt accession (P12345, Q9Y6K9, etc.)
        if len(query) >= 6 and len(query) <= 10 and query[0] in 'PQOAB' and any(c.isdigit() for c in query):
            search_query = f"accession:{query}"
        # Check if it's a short gene symbol (usually 2-10 chars, alphanumeric)
        elif len(query) <= 10 and query.replace('-', '').replace('_', '').isalnum():
            search_query = f"(gene:{query} OR accession:{query}) AND reviewed:true"
        else:
            # It's probably a protein name - use simple full text search
            # Don't encode for the query parameter, just use the raw query
            search_query = f"{query} AND reviewed:true"
        
        # Search UniProt
        search_url = "https://rest.uniprot.org/uniprotkb/search"
        params = {
            "query": search_query,
            "format": "json",
            "size": 5,
            "fields": "accession,id,gene_names,protein_name,organism_name,sequence,length"
        }
        
        logger.info(f"UniProt search query: {search_query}")
        response = requests.get(search_url, params=params, timeout=30)
        
        if response.status_code != 200:
            # Try a simpler full-text search as fallback
            logger.warning(f"UniProt structured search failed ({response.status_code}), trying full-text search")
            params["query"] = query
            response = requests.get(search_url, params=params, timeout=30)
            
            if response.status_code != 200:
                return {
                    "status": "error",
                    "message": f"UniProt search unavailable (HTTP {response.status_code}). This is optional - other results are still valid.",
                    "note": "Protein sequence lookup failed but does not affect molecule generation results."
                }
        
        data = response.json()
        results = data.get("results", [])
        
        if not results:
            return {
                "status": "not_found",
                "message": f"No protein found for '{query}' in UniProt",
                "note": "This is optional - molecule generation and validation results are still valid.",
                "suggestions": [
                    "Try the official gene symbol (e.g., 'Mpro' or '3CLpro')",
                    "Try the UniProt accession ID (e.g., 'P0DTD1' for SARS-CoV-2 polyprotein)",
                    "For viral proteins, try searching by virus name + gene"
                ]
            }
        
        # Get the first result (usually the best match)
        protein = results[0]
        
        sequence = protein.get("sequence", {}).get("value", "")
        seq_length = len(sequence)
        
        # Truncate long sequences to avoid overwhelming the LLM
        # Keep first 100 and last 50 residues for very long sequences
        if len(sequence) > 200:
            sequence_display = f"{sequence[:100]}...({seq_length - 150} residues omitted)...{sequence[-50:]}"
        else:
            sequence_display = sequence
        
        return {
            "status": "success",
            "accession": protein.get("primaryAccession"),
            "entry_name": protein.get("uniProtkbId"),
            "gene_name": protein.get("genes", [{}])[0].get("geneName", {}).get("value", ""),
            "protein_name": protein.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", ""),
            "organism": protein.get("organism", {}).get("scientificName", ""),
            "length": seq_length,
            "sequence_preview": sequence_display,
            "full_sequence_available": seq_length > 200,
            "uniprot_url": f"https://www.uniprot.org/uniprotkb/{protein.get('primaryAccession')}"
        }
        
    except requests.Timeout:
        return {
            "status": "error", 
            "message": "UniProt request timed out",
            "note": "This is optional - other results are still valid."
        }
    except Exception as e:
        logger.error(f"UniProt search error: {e}")
        return {
            "status": "error", 
            "message": f"UniProt search failed: {str(e)}",
            "note": "This is optional - molecule generation and validation results are still valid."
        }


# =============================================================================
# DrugBank Search (Limited free API)
# =============================================================================

def search_drugbank(
    query: str,
    search_by: str = "drug"
) -> Dict[str, Any]:
    """
    Search DrugBank-like information (using alternative free sources).
    
    Note: Full DrugBank API requires subscription. This uses OpenFDA and other
    free sources as alternatives.
    
    Args:
        query: Drug name or target name
        search_by: Search by 'drug' or 'target'
    
    Returns:
        Dict with drug information
    """
    try:
        if search_by == "drug":
            # Use OpenFDA for drug information
            url = "https://api.fda.gov/drug/label.json"
            params = {
                "search": f'openfda.brand_name:"{query}" OR openfda.generic_name:"{query}"',
                "limit": 5
            }
        else:
            # For target search, use ChEMBL
            return search_chembl(query, limit=20)
        
        response = requests.get(url, params=params, timeout=30)
        
        if response.status_code == 404 or response.status_code == 400:
            return {
                "status": "not_found",
                "message": f"No drug found for '{query}'",
                "query": query
            }
        
        if response.status_code != 200:
            return {
                "status": "error",
                "message": f"FDA API request failed: {response.status_code}"
            }
        
        data = response.json()
        results = data.get("results", [])
        
        if not results:
            return {
                "status": "not_found",
                "message": f"No drug found for '{query}'"
            }
        
        # Extract drug info from first result
        drug = results[0]
        openfda = drug.get("openfda", {})
        
        return {
            "status": "success",
            "query": query,
            "brand_name": openfda.get("brand_name", ["N/A"])[0],
            "generic_name": openfda.get("generic_name", ["N/A"])[0],
            "manufacturer": openfda.get("manufacturer_name", ["N/A"])[0],
            "substance_name": openfda.get("substance_name", []),
            "route": openfda.get("route", []),
            "product_type": openfda.get("product_type", ["N/A"])[0],
            "indications": drug.get("indications_and_usage", ["N/A"])[0][:500] if drug.get("indications_and_usage") else "N/A",
            "mechanism": drug.get("mechanism_of_action", ["N/A"])[0][:500] if drug.get("mechanism_of_action") else "N/A"
        }
        
    except requests.Timeout:
        return {"status": "error", "message": "DrugBank/FDA request timed out"}
    except Exception as e:
        logger.error(f"DrugBank search error: {e}")
        return {"status": "error", "message": f"DrugBank search failed: {str(e)}"}


# =============================================================================
# Combined Search
# =============================================================================

def search_all_databases(
    query: str,
    search_type: str = "auto"
) -> Dict[str, Any]:
    """
    Search multiple databases for compound/target information.
    
    Args:
        query: Search query (compound name, SMILES, gene name)
        search_type: 'compound', 'target', or 'auto' to detect
    
    Returns:
        Combined results from all databases
    """
    results = {
        "query": query,
        "search_type": search_type
    }
    
    # Detect search type if auto
    if search_type == "auto":
        # Simple heuristics
        if any(c in query for c in ['=', '(', ')', '#', '@']):
            search_type = "compound"  # Likely SMILES
        elif query.isupper() and len(query) <= 10:
            search_type = "target"  # Likely gene symbol
        else:
            search_type = "compound"  # Default to compound
    
    if search_type == "compound":
        results["pubchem"] = search_pubchem(query, "name")
        results["drugbank"] = search_drugbank(query, "drug")
    else:
        results["uniprot"] = get_protein_sequence(query)
        results["chembl"] = search_chembl(query, limit=20)
    
    return results
