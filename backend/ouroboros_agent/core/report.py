"""
Experiment Report Generator - Auto-generate structured research reports.

Generates Markdown reports from Ouroboros Agent experiments including:
- Molecular validation results
- Similarity analysis
- Virtual screening results
- Property predictions
- Molecular generation summaries
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from ouroboros_agent.core.provenance import build_manifest, write_manifest
import pandas as pd


class ReportGenerator:
    """
    Generate structured experiment reports in Markdown format.
    
    Example:
        >>> generator = ReportGenerator("My Drug Discovery Project")
        >>> generator.add_section("Molecule Validation", validation_results)
        >>> generator.add_similarity_analysis(similarity_results)
        >>> report = generator.generate()
        >>> generator.save("experiment_report.md")
    """
    
    def __init__(
        self,
        title: str = "Ouroboros Experiment Report",
        author: str = "Ouroboros Agent",
        description: str = ""
    ):
        """
        Initialize report generator.
        
        Args:
            title: Report title
            author: Report author
            description: Project description
        """
        self.title = title
        self.author = author
        self.description = description
        self.created_at = datetime.now()
        self.sections: List[Dict[str, Any]] = []
        self.summary_stats: Dict[str, Any] = {}
    
    def add_section(
        self,
        title: str,
        content: Union[str, Dict, List, pd.DataFrame],
        section_type: str = "text"
    ):
        """
        Add a section to the report.
        
        Args:
            title: Section title
            content: Section content (text, dict, list, or DataFrame)
            section_type: Type of section (text, table, code, results)
        """
        self.sections.append({
            "title": title,
            "content": content,
            "type": section_type,
            "timestamp": datetime.now()
        })
    
    def add_molecule_validation(self, results: Union[Dict, List[Dict]]):
        """Add molecule validation results section."""
        if isinstance(results, dict):
            results = [results]
        
        # Build table
        table_data = []
        for r in results:
            if r.get("valid", False):
                table_data.append({
                    "SMILES": r.get("canonical_smiles", r.get("smiles", "N/A")),
                    "Valid": "✅",
                    "MW": f"{r.get('molecular_weight', 0):.2f}",
                    "Atoms": r.get("num_atoms", "N/A"),
                    "Formula": r.get("molecular_formula", "N/A")
                })
            else:
                table_data.append({
                    "SMILES": r.get("smiles", "N/A"),
                    "Valid": "❌",
                    "MW": "-",
                    "Atoms": "-",
                    "Formula": "-",
                    "Error": r.get("error", "Unknown error")
                })
        
        df = pd.DataFrame(table_data)
        self.add_section("Molecule Validation", df, "table")
        
        # Update stats
        valid_count = sum(1 for r in results if r.get("valid", False))
        self.summary_stats["molecules_validated"] = len(results)
        self.summary_stats["valid_molecules"] = valid_count
    
    def add_similarity_analysis(
        self,
        results: Union[Dict, List[Dict]],
        title: str = "Molecular Similarity Analysis"
    ):
        """Add similarity analysis results."""
        if isinstance(results, dict):
            results = [results]
        
        content = f"### Pairwise Similarity Results\n\n"
        
        for r in results:
            sim = r.get("similarity", 0)
            metric = r.get("metric", "tanimoto")
            
            # Visual similarity bar
            bar_length = int(sim * 20)
            bar = "█" * bar_length + "░" * (20 - bar_length)
            
            content += f"""
**Molecule 1**: `{r.get('smiles1', 'N/A')}`  
**Molecule 2**: `{r.get('smiles2', 'N/A')}`  
**Similarity** ({metric}): **{sim:.4f}**  
`[{bar}]` {sim*100:.1f}%

---
"""
        
        # Interpretation
        if results:
            avg_sim = sum(r.get("similarity", 0) for r in results) / len(results)
            if avg_sim > 0.7:
                interpretation = "High similarity - molecules share significant structural features"
            elif avg_sim > 0.4:
                interpretation = "Moderate similarity - some shared features"
            else:
                interpretation = "Low similarity - structurally distinct molecules"
            
            content += f"\n**Interpretation**: {interpretation}\n"
            self.summary_stats["avg_similarity"] = avg_sim
        
        self.add_section(title, content, "text")
    
    def add_property_prediction(
        self,
        results: Union[Dict, pd.DataFrame],
        title: str = "Property Predictions"
    ):
        """Add property prediction results."""
        if isinstance(results, dict):
            if "predictions" in results:
                df = pd.DataFrame(results["predictions"])
            else:
                df = pd.DataFrame([results])
        else:
            df = results
        
        self.add_section(title, df, "table")
        self.summary_stats["properties_predicted"] = len(df.columns) - 1  # minus SMILES column
    
    def add_generation_results(
        self,
        results: Union[Dict, pd.DataFrame],
        title: str = "Molecular Generation Results"
    ):
        """Add molecular generation results."""
        if isinstance(results, dict):
            content = f"""
### Generation Summary

- **Total molecules generated**: {results.get('total_generated', 'N/A')}
- **Unique molecules**: {results.get('unique_count', 'N/A')}
- **Valid molecules**: {results.get('valid_count', 'N/A')}
- **Success rate**: {results.get('success_rate', 0)*100:.1f}%

"""
            if "top_molecules" in results:
                content += "### Top Generated Molecules\n\n"
                for i, mol in enumerate(results["top_molecules"][:10], 1):
                    content += f"{i}. `{mol.get('smiles', 'N/A')}` (Score: {mol.get('score', 0):.4f})\n"
            
            self.add_section(title, content, "text")
            self.summary_stats["molecules_generated"] = results.get('unique_count', 0)
        else:
            self.add_section(title, results.head(20), "table")
            self.summary_stats["molecules_generated"] = len(results)
    
    def add_screening_results(
        self,
        results: Union[Dict, pd.DataFrame],
        title: str = "Virtual Screening Results"
    ):
        """Add virtual screening results."""
        if isinstance(results, dict):
            df = pd.DataFrame(results.get("top_hits", []))
            summary = f"""
### Screening Summary

- **Library size**: {results.get('library_size', 'N/A')}
- **Hits found**: {results.get('hits_count', 'N/A')}
- **Similarity threshold**: {results.get('threshold', 'N/A')}

### Top Hits
"""
            self.add_section(title, summary, "text")
            if not df.empty:
                self.add_section("Top Screening Hits", df.head(20), "table")
        else:
            self.add_section(title, results.head(20), "table")
    
    def add_conversation_log(self, messages: List[Dict[str, Any]]):
        """Add conversation history to report."""
        content = "### Agent Conversation Log\n\n"
        
        for msg in messages:
            role = msg.get("role", "unknown")
            if role == "system":
                continue  # Skip system prompt
            elif role == "user":
                content += f"**🧑 User**: {msg.get('content', '')}\n\n"
            elif role == "assistant":
                text = msg.get("content", "")
                if text:
                    content += f"**🤖 Agent**: {text}\n\n"
            elif role == "tool":
                # Summarize tool result
                try:
                    result = json.loads(msg.get("content", "{}"))
                    if "error" in result:
                        content += f"**⚠️ Tool Error**: {result['error']}\n\n"
                    else:
                        content += f"**🔧 Tool Result**: _(data received)_\n\n"
                except:
                    pass
        
        self.add_section("Conversation Log", content, "text")
    
    def _dataframe_to_markdown(self, df: pd.DataFrame) -> str:
        """Convert DataFrame to Markdown table without requiring tabulate."""
        if df.empty:
            return "*No data*\n"
        
        # Get column headers
        headers = list(df.columns)
        
        # Build header row
        header_row = "| " + " | ".join(str(h) for h in headers) + " |"
        separator = "|" + "|".join(["---"] * len(headers)) + "|"
        
        # Build data rows
        rows = []
        for _, row in df.iterrows():
            row_str = "| " + " | ".join(str(v) if pd.notna(v) else "" for v in row) + " |"
            rows.append(row_str)
        
        return header_row + "\n" + separator + "\n" + "\n".join(rows) + "\n"
    
    def _format_section(self, section: Dict[str, Any]) -> str:
        """Format a single section to Markdown."""
        title = section["title"]
        content = section["content"]
        section_type = section["type"]
        
        md = f"\n## {title}\n\n"
        
        if section_type == "table" and isinstance(content, pd.DataFrame):
            md += self._dataframe_to_markdown(content)
        elif section_type == "code":
            md += f"```\n{content}\n```\n"
        elif isinstance(content, dict):
            md += "```json\n"
            md += json.dumps(content, indent=2, ensure_ascii=False)
            md += "\n```\n"
        elif isinstance(content, list):
            for item in content:
                md += f"- {item}\n"
        else:
            md += str(content)
            md += "\n"
        
        return md
    
    def generate(self) -> str:
        """
        Generate the complete Markdown report.
        
        Returns:
            Complete report as Markdown string
        """
        # Header
        report = f"""# {self.title}

**Author**: {self.author}  
**Generated**: {self.created_at.strftime('%Y-%m-%d %H:%M:%S')}  

---

"""
        
        if self.description:
            report += f"{self.description}\n\n---\n"
        
        # Executive Summary
        if self.summary_stats:
            report += "\n## Executive Summary\n\n"
            report += "| Metric | Value |\n|--------|-------|\n"
            for key, value in self.summary_stats.items():
                formatted_key = key.replace("_", " ").title()
                if isinstance(value, float):
                    report += f"| {formatted_key} | {value:.4f} |\n"
                else:
                    report += f"| {formatted_key} | {value} |\n"
            report += "\n"
        
        # Sections
        for section in self.sections:
            report += self._format_section(section)
        
        # Footer
        report += f"""
---

*Report generated by Ouroboros Agent*  
*Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        return report
    
    def save(
        self,
        filepath: str,
        format: str = "markdown"
    ) -> str:
        """
        Save the report to a file.
        
        Args:
            filepath: Output file path
            format: Output format (markdown, html)
        
        Returns:
            Absolute path to saved file
        """
        report = self.generate()
        
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "html":
            try:
                import markdown
                html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{self.title}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; 
               max-width: 900px; margin: 0 auto; padding: 20px; line-height: 1.6; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        code {{ background: #f4f4f4; padding: 2px 6px; border-radius: 3px; }}
        pre {{ background: #f4f4f4; padding: 15px; border-radius: 5px; overflow-x: auto; }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; border-bottom: 1px solid #bdc3c7; padding-bottom: 5px; }}
    </style>
</head>
<body>
{markdown.markdown(report, extensions=['tables', 'fenced_code'])}
</body>
</html>"""
                path = path.with_suffix('.html')
                path.write_text(html_content, encoding='utf-8')
            except ImportError:
                # Fall back to markdown
                path.write_text(report, encoding='utf-8')
        else:
            path.write_text(report, encoding='utf-8')
        
        return str(path.absolute())


def generate_experiment_report(
    title: str,
    results: Dict[str, Any],
    output_path: Optional[str] = None,
    conversation_history: Optional[List[Dict]] = None
) -> str:
    """
    Quick function to generate a report from experiment results.
    
    Args:
        title: Report title
        results: Dictionary of results by category
        output_path: Optional path to save report
        conversation_history: Optional agent conversation log
    
    Returns:
        Generated report as Markdown string
    
    Example:
        >>> results = {
        ...     "validation": [{"smiles": "CCO", "valid": True, ...}],
        ...     "similarity": [{"smiles1": "CCO", "smiles2": "CCCO", "similarity": 0.8}],
        ... }
        >>> report = generate_experiment_report("My Experiment", results)
    """
    generator = ReportGenerator(title=title)
    
    if "validation" in results:
        generator.add_molecule_validation(results["validation"])
    
    if "similarity" in results:
        generator.add_similarity_analysis(results["similarity"])
    
    if "properties" in results:
        generator.add_property_prediction(results["properties"])
    
    if "generation" in results:
        generator.add_generation_results(results["generation"])
    
    if "screening" in results:
        generator.add_screening_results(results["screening"])
    
    if conversation_history:
        generator.add_conversation_log(conversation_history)
    
    manifest = results.get("_manifest") if isinstance(results.get("_manifest"), dict) else build_manifest(
        artifact_type="experiment_report",
        job_id=results.get("job_id"),
        source_version=results.get("source_version", "unknown"),
        random_seed=results.get("random_seed"),
        models=results.get("models"),
        providers=results.get("providers"),
        warnings=results.get("warnings"),
        failures=results.get("failures"),
    )
    generator.add_section("Reproducibility Manifest", manifest, "results")

    report = generator.generate()

    if output_path:
        saved_path = Path(generator.save(output_path))
        write_manifest(saved_path.with_suffix(saved_path.suffix + ".manifest.json"), manifest, saved_path)

    return report
