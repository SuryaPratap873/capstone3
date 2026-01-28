"""
Agentic AI loop for autonomous clinical insights exploration and recommendations.
Orchestrates multiple tools and uses LLM for reasoning.
"""
import os
import sys
import pandas as pd
from typing import Dict, List, Any, Optional
from enum import Enum

# Fix Windows encoding issue
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except:
        pass

from src.data_loader import load_clinical_data, preprocess_data, get_patient_summary
from src.issue_detection import generate_issue_report
from src.cohort_analysis import (
    compare_cohorts, statistical_comparison, dosage_effectiveness_analysis
)
from src.scenario_simulation import (
    simulate_dosage_change, compare_dosage_scenarios, population_scenario
)
from src.genai_interface import GenAIInterface
from src.agent.memory import AgentMemory


class AgentState(Enum):
    """Agent state enumeration."""
    IDLE = "idle"
    ANALYZING = "analyzing"
    REASONING = "reasoning"
    RECOMMENDING = "recommending"
    COMPLETE = "complete"


class ClinicalInsightsAgent:
    """Autonomous agent for clinical trial analysis and recommendations."""
    
    def __init__(self, genai_config: Optional[Dict] = None):
        """
        Initialize clinical insights agent.
        
        Args:
            genai_config: Configuration for GenAI interface
        """
        self.state = AgentState.IDLE
        self.memory = AgentMemory()
        self.df = None
        self.analysis_results = {}
        
        try:
            self.genai = GenAIInterface() if genai_config is None else GenAIInterface(
                **genai_config
            )
            self.has_genai = True
            print("[Agent] GenAI interface initialized successfully")
        except ValueError as e:
            print(f"[Agent] GenAI interface not available: {str(e)}")
            self.genai = None
            self.has_genai = False
        except Exception as e:
            print(f"[Agent] Unexpected error initializing GenAI: {str(e)}")
            self.genai = None
            self.has_genai = False
    
    def load_data(self, filepath: str) -> Dict:
        """Load and preprocess clinical data."""
        self.state = AgentState.ANALYZING
        self.df = load_clinical_data(filepath)
        self.df = preprocess_data(self.df)
        
        result = {
            'status': 'success',
            'patients': self.df['patient_id'].nunique(),
            'records': len(self.df),
            'date_range': f"{self.df['visit_date'].min().date()} to {self.df['visit_date'].max().date()}"
        }
        
        self.memory.add_message(
            role='agent',
            content=f"Loaded dataset with {result['patients']} patients and {result['records']} records",
            context_type='analysis'
        )
        
        return result
    
    def analyze_issues(self) -> Dict:
        """Identify issues in clinical data."""
        if self.df is None:
            return {'error': 'Data not loaded'}
        
        self.state = AgentState.ANALYZING
        report = generate_issue_report(self.df)
        self.analysis_results['issue_report'] = report
        
        summary = report['summary']
        self.memory.add_message(
            role='agent',
            content=f"Issue Analysis: {summary}",
            context_type='analysis'
        )
        
        return report
    
    def analyze_cohorts(self) -> Dict:
        """Compare trial outcomes between cohorts."""
        if self.df is None:
            return {'error': 'Data not loaded'}
        
        self.state = AgentState.ANALYZING
        
        cohort_comparison = compare_cohorts(self.df)
        stat_comparison = statistical_comparison(self.df)
        dosage_analysis = dosage_effectiveness_analysis(self.df)
        
        results = {
            'cohort_metrics': cohort_comparison,
            'statistical_tests': stat_comparison,
            'dosage_effectiveness': dosage_analysis
        }
        
        self.analysis_results['cohort_analysis'] = results
        self.memory.add_message(
            role='agent',
            content=f"Cohort Analysis: Compared {len(cohort_comparison)} cohorts",
            context_type='analysis'
        )
        
        return results
    
    def simulate_interventions(self, patient_id: str = None) -> Dict:
        """Simulate potential interventions."""
        if self.df is None:
            return {'error': 'Data not loaded'}
        
        self.state = AgentState.ANALYZING
        
        if patient_id:
            # Simulate for specific patient
            dosage_sims = simulate_dosage_change(self.df, patient_id, 75)
            dosage_comparison = compare_dosage_scenarios(self.df, patient_id)
            
            results = {
                'patient_id': patient_id,
                'dosage_simulation': dosage_sims,
                'dosage_comparison': dosage_comparison
            }
        else:
            # Population-level simulation
            results = {
                'population_scenario': population_scenario(self.df, 10)
            }
        
        self.analysis_results['simulations'] = results
        self.memory.add_message(
            role='agent',
            content=f"Simulation completed for {patient_id or 'population'}",
            context_type='analysis'
        )
        
        return results
    
    def generate_insights(self) -> Dict:
        """Generate GenAI-powered insights from analysis."""
        self.state = AgentState.REASONING
        
        if not self.has_genai:
            return {'warning': 'GenAI not available - returning analysis only'}
        
        insights = {}
        
        # Analyze doctor notes
        if self.df is not None and 'doctor_notes' in self.df.columns:
            notes_sample = self.df['doctor_notes'].unique().tolist()[:20]
            notes_analysis = self.genai.summarize_doctor_notes(notes_sample)
            insights['doctor_notes_analysis'] = notes_analysis
        
        # Generate adverse event analysis
        if 'adverse_events' in self.analysis_results.get('issue_report', {}):
            adverse_analysis = self.genai.analyze_adverse_events(
                self.analysis_results['issue_report']['adverse_events'][:10]
            )
            insights['adverse_event_analysis'] = adverse_analysis
        
        self.analysis_results['genai_insights'] = insights
        self.memory.add_message(
            role='agent',
            content="Generated GenAI insights",
            context_type='finding'
        )
        
        return insights
    
    def generate_recommendations(self) -> Dict:
        """Generate actionable recommendations."""
        self.state = AgentState.RECOMMENDING
        
        recommendations = {
            'immediate_actions': [],
            'follow_up_investigations': [],
            'long_term_adjustments': []
        }
        
        # Extract key issues
        if 'issue_report' in self.analysis_results:
            report = self.analysis_results['issue_report']
            
            if report['summary']['non_compliant_count'] > 5:
                recommendations['immediate_actions'].append(
                    "Implement patient compliance monitoring program"
                )
            
            if report['summary']['adverse_event_patients'] > 10:
                recommendations['immediate_actions'].append(
                    "Escalate adverse event review to safety committee"
                )
            
            if report['summary']['poor_efficacy_patients'] > 20:
                recommendations['follow_up_investigations'].append(
                    "Investigate dosage optimization for low-efficacy cohort"
                )
        
        # GenAI recommendations
        if self.has_genai and self.analysis_results:
            genai_recs = self.genai.generate_next_steps(
                self.analysis_results,
                self.analysis_results.get('issue_report', {})
            )
            if genai_recs.get('status') == 'success':
                recommendations['genai_recommendations'] = genai_recs['recommendations']
        
        self.analysis_results['recommendations'] = recommendations
        self.memory.add_message(
            role='agent',
            content="Generated recommendations",
            context_type='recommendation'
        )
        
        return recommendations
    
    def generate_regulatory_summary(self, trial_name: str = "Clinical Trial") -> Dict:
        """Generate FDA-aligned regulatory summary."""
        if not self.has_genai:
            return {'error': 'GenAI required for regulatory summary'}
        
        cohort_data = self.analysis_results.get('cohort_analysis', {})
        issue_report = self.analysis_results.get('issue_report', {})
        
        findings = f"Analyzed {self.df['patient_id'].nunique()} patients" if self.df is not None else "Analysis pending"
        
        summary = self.genai.generate_regulatory_summary(
            trial_name=trial_name,
            cohort_data=cohort_data,
            issue_report=issue_report,
            findings=findings
        )
        
        self.memory.add_message(
            role='agent',
            content="Generated regulatory summary",
            context_type='finding'
        )
        
        return summary
    
    def run_full_analysis(self, filepath: str, trial_name: str = "Clinical Trial") -> Dict:
        """Execute complete analysis pipeline."""
        self.state = AgentState.ANALYZING
        
        results = {
            'data_loading': self.load_data(filepath),
            'issue_analysis': self.analyze_issues(),
            'cohort_analysis': self.analyze_cohorts(),
            'simulations': self.simulate_interventions(),
            'insights': self.generate_insights(),
            'recommendations': self.generate_recommendations(),
        }
        
        # Add regulatory summary if GenAI available
        if self.has_genai:
            results['regulatory_summary'] = self.generate_regulatory_summary(trial_name)
        
        self.state = AgentState.COMPLETE
        self.memory.add_message(
            role='agent',
            content="Full analysis pipeline completed",
            context_type='finding'
        )
        
        return results
    
    def get_memory_summary(self) -> str:
        """Get summary of agent memory and context."""
        return self.memory.get_analysis_summary()
