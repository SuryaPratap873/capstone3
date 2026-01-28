"""
Streamlit UI for Clinical Insights Assistant.
Run with: streamlit run src/ui/streamlit_app.py
"""
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import generate_synthetic_clinical_data, load_clinical_data, preprocess_data
from src.issue_detection import generate_issue_report
from src.cohort_analysis import (
    compare_cohorts, statistical_comparison, dosage_effectiveness_analysis,
    compliance_impact_analysis, timeline_analysis
)
from src.scenario_simulation import (
    simulate_dosage_change, compare_dosage_scenarios, population_scenario
)
from src.agent.agent_core import ClinicalInsightsAgent


# Page config
st.set_page_config(
    page_title="Clinical Insights Assistant",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("💊 GenAI-Powered Clinical Insights Assistant")
st.markdown("""
This application analyzes pharmaceutical clinical trial data to detect issues,
compare outcomes, simulate interventions, and generate regulatory-ready insights.
""")

# Sidebar
with st.sidebar:
    st.header("Data Management")
    
    use_synthetic = st.checkbox("Generate synthetic data", value=True)
    
    if use_synthetic:
        col1, col2 = st.columns(2)
        with col1:
            num_patients = st.number_input("Number of patients", 50, 500, 200)
        with col2:
            days_per_patient = st.number_input("Days per patient", 10, 60, 30)
        
        if st.button("Generate & Load Data"):
            with st.spinner("Generating synthetic dataset..."):
                df = generate_synthetic_clinical_data(num_patients, days_per_patient)
                st.session_state.df = df
                st.session_state.data_loaded = True
                st.success(f"✓ Generated {len(df)} records for {df['patient_id'].nunique()} patients")
    else:
        uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.session_state.data_loaded = True
            st.success(f"✓ Loaded {len(df)} records")
    
    if st.session_state.get('data_loaded'):
        st.divider()
        st.subheader("Trial Configuration")
        trial_name = st.text_input("Trial Name", "ClinicalTrial-2024")
        st.session_state.trial_name = trial_name

# Main content tabs
if st.session_state.get('data_loaded'):
    df = st.session_state.df
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Data Overview",
        "⚠️ Issue Detection",
        "📈 Cohort Analysis",
        "🎯 Scenario Simulation",
        "🤖 AI Insights",
        "📋 Recommendations"
    ])
    
    # ===== TAB 1: Data Overview =====
    with tab1:
        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", len(df))
        col2.metric("Patients", df['patient_id'].nunique())
        col3.metric("Trial Days (avg)", f"{df.groupby('patient_id')['trial_day'].max().mean():.0f}")
        col4.metric("Date Range", f"{(df['visit_date'].max() - df['visit_date'].min()).days} days")
        
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Cohort Distribution")
            cohort_counts = df['patient_id'].groupby(df['cohort']).nunique()
            fig = px.pie(values=cohort_counts.values, names=cohort_counts.index, title="Patients by Cohort")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Dosage Distribution")
            dosage_counts = df['dosage_mg'].value_counts().sort_index()
            fig = px.bar(x=dosage_counts.index, y=dosage_counts.values, title="Records by Dosage", labels={'x': 'Dosage (mg)', 'y': 'Count'})
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Sample Data")
        st.dataframe(df.head(20), use_container_width=True)
    
    # ===== TAB 2: Issue Detection =====
    with tab2:
        st.subheader("⚠️ Clinical Issue Detection")
        
        if st.button("Run Issue Detection"):
            with st.spinner("Analyzing for issues..."):
                report = generate_issue_report(df)
                
                st.session_state.issue_report = report
                
                summary = report['summary']
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Non-Compliant Patients", summary['non_compliant_count'])
                col2.metric("Adverse Event Patients", summary['adverse_event_patients'])
                col3.metric("Anomalous Patients", summary['anomalous_patients'])
                col4.metric("Poor Efficacy Patients", summary['poor_efficacy_patients'])
                
                st.divider()
                
                # Non-compliance
                st.subheader("Non-Compliance Issues")
                if report['non_compliance']:
                    nc_df = pd.DataFrame(report['non_compliance'][:20])
                    st.dataframe(nc_df, use_container_width=True)
                    st.caption(f"Showing top 20 of {len(report['non_compliance'])} non-compliant patients")
                
                # Adverse events
                st.subheader("Adverse Events")
                if report['adverse_events']:
                    ae_df = pd.DataFrame(report['adverse_events'][:20])
                    st.dataframe(ae_df, use_container_width=True)
                    st.caption(f"Showing top 20 of {len(report['adverse_events'])} patients with adverse events")
                
                # Efficacy issues
                st.subheader("Poor Efficacy Cases")
                if report['efficacy_issues']:
                    eff_df = pd.DataFrame(report['efficacy_issues'][:20])
                    st.dataframe(eff_df, use_container_width=True)
                    st.caption(f"Showing top 20 of {len(report['efficacy_issues'])} poor efficacy cases")
    
    # ===== TAB 3: Cohort Analysis =====
    with tab3:
        st.subheader("📈 Cohort Comparison")
        
        if st.button("Analyze Cohorts"):
            with st.spinner("Running cohort analysis..."):
                cohort_comp = compare_cohorts(df)
                stat_comp = statistical_comparison(df)
                dosage_analysis = dosage_effectiveness_analysis(df)
                compliance_analysis = compliance_impact_analysis(df)
                
                st.session_state.cohort_analysis = {
                    'comparison': cohort_comp,
                    'statistical': stat_comp,
                    'dosage': dosage_analysis,
                    'compliance': compliance_analysis
                }
                
                # Cohort comparison
                st.subheader("Cohort Metrics")
                cohort_df = pd.DataFrame(cohort_comp).T
                st.dataframe(cohort_df, use_container_width=True)
                
                # Statistical test results
                if 'error' not in stat_comp:
                    st.subheader("Statistical Significance Tests")
                    col1, col2 = st.columns(2)
                    with col1:
                        t_test = stat_comp['t_test']
                        st.metric("T-Test p-value", f"{t_test['p_value']:.4f}",
                                 delta="Significant" if t_test['significant'] else "Not significant")
                    with col2:
                        mw_test = stat_comp['mann_whitney_u']
                        st.metric("Mann-Whitney U p-value", f"{mw_test['p_value']:.4f}",
                                 delta="Significant" if mw_test['significant'] else "Not significant")
                
                # Dosage effectiveness
                st.subheader("Dosage Effectiveness")
                dosage_df = pd.DataFrame(dosage_analysis).T
                st.dataframe(dosage_df, use_container_width=True)
                
                # Outcome by dosage chart
                dosage_outcomes = []
                for dosage, data in dosage_analysis.items():
                    dosage_outcomes.append({'Dosage': dosage, 'Avg Outcome': data['avg_outcome']})
                dosage_chart_df = pd.DataFrame(dosage_outcomes)
                fig = px.bar(dosage_chart_df, x='Dosage', y='Avg Outcome', title="Average Outcome by Dosage")
                st.plotly_chart(fig, use_container_width=True)
    
    # ===== TAB 4: Scenario Simulation =====
    with tab4:
        st.subheader("🎯 Clinical Scenario Simulation")
        
        sim_mode = st.radio("Select simulation type", ["Individual Patient", "Population-Level"])
        
        if sim_mode == "Individual Patient":
            patient_id = st.selectbox("Select patient", df['patient_id'].unique())
            new_dosage = st.slider("Simulate new dosage (mg)", 25, 150, 75)
            days_ahead = st.slider("Simulate days ahead", 5, 30, 10)
            
            if st.button("Run Patient Simulation"):
                with st.spinner("Simulating dosage change..."):
                    sim_result = simulate_dosage_change(df, patient_id, new_dosage, days_ahead)
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Current Dosage", f"{sim_result['current_dosage']:.0f} mg")
                    col2.metric("New Dosage", f"{sim_result['new_dosage']:.0f} mg")
                    col3.metric("Expected Change", f"{sim_result['expected_improvement']:+.2f}")
                    
                    st.info(f"**Recommendation:** {sim_result['recommendation']}")
                    
                    # Projection chart
                    sim_df = pd.DataFrame(sim_result['simulation_days'])
                    fig = px.line(sim_df, x='simulated_day', y='projected_outcome',
                                 title="Projected Outcome Over Time")
                    st.plotly_chart(fig, use_container_width=True)
        
        else:  # Population-level
            dosage_change = st.slider("Dosage change (mg)", -50, 50, 10)
            
            if st.button("Run Population Simulation"):
                with st.spinner("Simulating population-level dosage change..."):
                    pop_sim = population_scenario(df, dosage_change)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Population Size", pop_sim['population_size'])
                    col2.metric("Current Avg Outcome", f"{pop_sim['avg_current_outcome']:.2f}")
                    col3.metric("Projected Avg Outcome", f"{pop_sim['avg_projected_outcome']:.2f}")
                    col4.metric("Population Improvement", f"{pop_sim['population_improvement']:+.2f}")
                    
                    st.metric("Patients Improving", pop_sim['patients_improving'],
                             delta=f"vs {pop_sim['patients_worsening']} worsening")
    
    # ===== TAB 5: AI Insights =====
    with tab5:
        st.subheader("🤖 GenAI-Powered Insights")
        
        st.info("GenAI features require Azure OpenAI credentials (AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION)")
        
        if st.button("Generate AI Insights"):
            with st.spinner("Generating AI insights..."):
                try:
                    agent = ClinicalInsightsAgent()
                    
                    # Check if GenAI is available
                    if not agent.has_genai or agent.genai is None:
                        st.warning("⚠️ GenAI features are not available. Please ensure all Azure OpenAI credentials are set in your environment.")
                    else:
                        # Summarize doctor notes
                        notes_sample = df['doctor_notes'].unique()[:15].tolist()
                        notes_summary = agent.genai.summarize_doctor_notes(notes_sample)
                        
                        if notes_summary.get('status') == 'success':
                            st.subheader("Doctor Notes Analysis")
                            st.write(notes_summary['summary'])
                        else:
                            st.error(f"Error: {notes_summary.get('error', 'Unknown error')}")
                        
                        # Analyze adverse events if we have detection results
                        if st.session_state.get('issue_report'):
                            ae_list = st.session_state.issue_report.get('adverse_events', [])[:10]
                            if ae_list:
                                ae_analysis = agent.genai.analyze_adverse_events(ae_list)
                                if ae_analysis.get('status') == 'success':
                                    st.subheader("Adverse Event Analysis")
                                    st.write(ae_analysis['analysis'])
                
                except Exception as e:
                    st.error(f"GenAI error: {str(e)}")
    
    # ===== TAB 6: Recommendations =====
    with tab6:
        st.subheader("📋 Clinical Recommendations")
        
        if st.button("Generate Recommendations"):
            with st.spinner("Generating recommendations..."):
                try:
                    agent = ClinicalInsightsAgent()
                    agent.df = df
                    agent.analysis_results['issue_report'] = generate_issue_report(df)
                    
                    recommendations = agent.generate_recommendations()
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.subheader("Immediate Actions")
                        for action in recommendations.get('immediate_actions', []):
                            st.success(f"• {action}")
                    
                    with col2:
                        st.subheader("Follow-Up Investigations")
                        for investigation in recommendations.get('follow_up_investigations', []):
                            st.info(f"• {investigation}")
                    
                    with col3:
                        st.subheader("Long-Term Adjustments")
                        for adjustment in recommendations.get('long_term_adjustments', []):
                            st.warning(f"• {adjustment}")
                    
                    # Regulatory summary
                    if agent.has_genai:
                        st.divider()
                        st.subheader("Regulatory Summary")
                        trial_name = st.session_state.get('trial_name', 'Clinical Trial')
                        
                        if st.button("Generate FDA-Ready Summary"):
                            with st.spinner("Generating regulatory summary..."):
                                reg_summary = agent.generate_regulatory_summary(trial_name)
                                if reg_summary.get('status') == 'success':
                                    st.write(reg_summary['summary'])
                
                except Exception as e:
                    st.error(f"Error: {str(e)}")

else:
    st.info("👈 Load data from the sidebar to begin analysis")
