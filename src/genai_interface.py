"""
GenAI interface for LLM-based summaries and analysis.
Requires Azure OpenAI credentials in environment variables
"""
import os
import sys
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv
from openai import AzureOpenAI
from pydantic import BaseModel

# Fix Windows encoding issue
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except:
        pass

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent / '.env'
try:
    if env_path.exists():
        load_dotenv(env_path, verbose=False)
    # Also load from current directory
    load_dotenv(verbose=False)
except Exception as e:
    print(f"Warning: Error loading .env file: {e}")


class GenAIConfig(BaseModel):
    """Configuration for GenAI interface."""
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    deployment: Optional[str] = None
    api_version: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 1500


class GenAIInterface:
    """Interface to Azure OpenAI for clinical insights generation."""
    
    def __init__(self, config: GenAIConfig = None):
        """Initialize GenAI interface with Azure OpenAI."""
        if config is None:
            config = GenAIConfig()
        
        self.config = config
        
        # Get Azure OpenAI credentials from environment
        api_key = config.api_key or os.getenv('AZURE_OPENAI_API_KEY')
        endpoint = config.endpoint or os.getenv('AZURE_OPENAI_ENDPOINT')
        deployment = config.deployment or os.getenv('AZURE_OPENAI_DEPLOYMENT')
        api_version = config.api_version or os.getenv('AZURE_OPENAI_API_VERSION')
        
        # Debug logging
        print("[GenAI] API Key present:", bool(api_key))
        print("[GenAI] Endpoint:", endpoint)
        print("[GenAI] Deployment:", deployment)
        print("[GenAI] API Version:", api_version)
        
        if not all([api_key, endpoint, deployment, api_version]):
            missing = []
            if not api_key:
                missing.append("AZURE_OPENAI_API_KEY")
            if not endpoint:
                missing.append("AZURE_OPENAI_ENDPOINT")
            if not deployment:
                missing.append("AZURE_OPENAI_DEPLOYMENT")
            if not api_version:
                missing.append("AZURE_OPENAI_API_VERSION")
            
            error_msg = (
                f"Azure OpenAI credentials not found. Missing: {', '.join(missing)}\n"
                f"Please set these environment variables in your .env file:\n"
                f"  AZURE_OPENAI_API_KEY=your_key\n"
                f"  AZURE_OPENAI_ENDPOINT=your_endpoint\n"
                f"  AZURE_OPENAI_DEPLOYMENT=gpt-4o\n"
                f"  AZURE_OPENAI_API_VERSION=2025-04-01-preview"
            )
            print("[GenAI ERROR]", error_msg)
            raise ValueError(error_msg)
        
        try:
            self.client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint
            )
            self.deployment = deployment
            self.temperature = config.temperature
            self.max_tokens = config.max_tokens
            print(f"[GenAI] Successfully initialized Azure OpenAI client")
        except Exception as e:
            error_msg = f"Failed to initialize Azure OpenAI client: {str(e)}"
            print(f"[GenAI ERROR] {error_msg}")
            raise ValueError(error_msg)
    
    def summarize_doctor_notes(self, notes: list) -> dict:
        """
        Summarize doctor notes and extract key themes.
        
        Args:
            notes: List of doctor note strings
        
        Returns:
            Dictionary with summary and extracted themes
        """
        notes_text = "\n".join([f"- {note}" for note in notes])
        
        prompt = f"""Analyze the following doctor notes from a clinical trial and:
1. Provide a concise summary (2-3 sentences)
2. Extract key themes (e.g., side effects, compliance issues, improvements)
3. Identify any anomalies or concerns

Doctor Notes:
{notes_text}

Provide response in structured format."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            return {
                'summary': response.choices[0].message.content,
                'tokens_used': response.usage.total_tokens,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def generate_regulatory_summary(
        self,
        trial_name: str,
        cohort_data: dict,
        issue_report: dict,
        findings: str
    ) -> dict:
        """
        Generate FDA-aligned regulatory summary.
        
        Args:
            trial_name: Name of the clinical trial
            cohort_data: Cohort comparison results
            issue_report: Issue detection report
            findings: Key findings from analysis
        
        Returns:
            Dictionary with regulatory summary
        """
        prompt = f"""Generate a 3-paragraph regulatory-ready summary for FDA submission based on:

Trial: {trial_name}
Cohort Data: {cohort_data}
Issues Detected: {issue_report.get('summary', {})}
Key Findings: {findings}

Format the summary as three paragraphs:
1. Trial Overview and Design
2. Safety and Efficacy Results
3. Conclusion and Recommendations

Use formal FDA-aligned language."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,  # Lower temperature for formal regulatory writing
                max_tokens=2000
            )
            
            return {
                'summary': response.choices[0].message.content,
                'tokens_used': response.usage.total_tokens,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def analyze_adverse_events(self, adverse_events: list) -> dict:
        """
        Analyze adverse events for patterns and severity.
        
        Args:
            adverse_events: List of adverse event records
        
        Returns:
            Dictionary with analysis
        """
        events_text = str(adverse_events)
        
        prompt = f"""Analyze these adverse events from a clinical trial:
{events_text}

Provide:
1. Summary of event distribution
2. Severity assessment
3. Correlation with dosage/compliance
4. Recommended monitoring actions

Use clinical language."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=1500
            )
            
            return {
                'analysis': response.choices[0].message.content,
                'tokens_used': response.usage.total_tokens,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def generate_next_steps(self, findings: dict, issues: dict) -> dict:
        """
        Generate recommended next steps based on findings.
        
        Args:
            findings: Analysis findings
            issues: Detected issues
        
        Returns:
            Dictionary with recommendations
        """
        prompt = f"""Based on these clinical trial findings and issues:
Findings: {findings}
Issues: {issues}

Recommend:
1. Immediate actions (next 7 days)
2. Follow-up investigations (next 2-4 weeks)
3. Long-term adjustments (beyond 4 weeks)
4. Regulatory considerations

Be specific and actionable."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=1500
            )
            
            return {
                'recommendations': response.choices[0].message.content,
                'tokens_used': response.usage.total_tokens,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
