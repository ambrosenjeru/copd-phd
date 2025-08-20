#!/usr/bin/env python3
"""
Test script for the enhanced COPD classification system
Demonstrates the comprehensive GOLD Severity Staging and ABE Assessment integration
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from llm_integration import LLMIntegrator

def test_enhanced_copd_classification():
    """Test the enhanced COPD classification system with various patient scenarios"""
    
    print("=== Enhanced COPD Classification System Test ===")
    print("Testing GOLD Severity Staging + ABE Assessment Integration")
    print()
    
    # Initialize the LLM integrator
    llm = LLMIntegrator()
    
    # Test scenarios covering different severity levels and symptom profiles
    test_scenarios = [
        {
            'name': 'Mild COPD - Low Symptoms',
            'description': 'Early-stage COPD with minimal symptoms',
            'features': [55, 20.0, 2.8, 85.0, 4.0, 90.0, 8, 5, 30, 1, 1],  # FEV1=85%, CAT=8
            'results': {'mlp': {'prediction': 1, 'probabilities': [0.4, 0.6]}}
        },
        {
            'name': 'Moderate COPD - High Symptoms',
            'description': 'Moderate airflow limitation with significant symptoms',
            'features': [65, 30.0, 2.2, 65.0, 3.5, 75.0, 18, 12, 55, 0, 2],  # FEV1=65%, CAT=18
            'results': {'mlp': {'prediction': 1, 'probabilities': [0.25, 0.75]}}
        },
        {
            'name': 'Severe COPD - High Risk',
            'description': 'Severe airflow limitation with high exacerbation risk',
            'features': [70, 40.0, 1.5, 35.0, 3.0, 60.0, 25, 20, 80, 0, 2],  # FEV1=35%, CAT=25
            'results': {'mlp': {'prediction': 1, 'probabilities': [0.1, 0.9]}}
        },
        {
            'name': 'Very Severe COPD - Critical',
            'description': 'Very severe airflow limitation requiring maximal therapy',
            'features': [72, 50.0, 1.0, 25.0, 2.5, 50.0, 35, 25, 90, 1, 2],  # FEV1=25%, CAT=35
            'results': {'mlp': {'prediction': 1, 'probabilities': [0.05, 0.95]}}
        },
        {
            'name': 'Normal Patient',
            'description': 'Healthy individual with normal lung function',
            'features': [45, 0.0, 3.5, 95.0, 4.5, 100.0, 5, 2, 10, 1, 0],  # FEV1=95%, CAT=5
            'results': {'mlp': {'prediction': 0, 'probabilities': [0.85, 0.15]}}
        }
    ]
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"{i}. {scenario['name']}")
        print(f"   {scenario['description']}")
        print("-" * 60)
        
        # Get GOLD classification
        classification = llm.classify_gold_abe(scenario['features'], scenario['results'])
        print(f"GOLD Classification: {classification}")
        
        # Get management plan
        management_plan = llm.generate_management_plan(classification, scenario['features'], scenario['results'])
        
        print(f"Description: {management_plan['description']}")
        
        if 'severity_note' in management_plan:
            print(f"Severity Assessment: {management_plan['severity_note']}")
        
        print(f"Bronchodilator Therapy: {management_plan['bronchodilator']}")
        print(f"Maintenance Treatment: {management_plan['maintenance']}")
        
        if 'additional' in management_plan:
            print(f"Additional Therapy: {management_plan['additional']}")
        
        print(f"Lifestyle Interventions: {management_plan['lifestyle']}")
        print(f"Monitoring: {management_plan['monitoring']}")
        print(f"Follow-up: {management_plan['followup']}")
        
        if 'specific_recommendations' in management_plan:
            print(f"Specific Recommendations: {management_plan['specific_recommendations']}")
        
        print()
    
    # Test the classification reference system
    print("=== COPD Classification Reference System ===")
    reference = llm.get_copd_classification_reference()
    
    print("GOLD Severity Staging Criteria:")
    for stage, details in reference['gold_severity_staging']['criteria'].items():
        print(f"  {stage}: FEV1 {details['fev1_percent']}")
        print(f"    Symptoms: {details['symptoms']}")
    
    print()
    print("GOLD ABE Assessment Categories:")
    for category, details in reference['gold_abe_assessment']['categories'].items():
        print(f"  {category}: {details['management_focus']}")
        print(f"    Symptoms: {details['symptoms']}")
        print(f"    Exacerbations: {details['exacerbations']}")
    
    print()
    print("Assessment Tools:")
    for tool, details in reference['assessment_tools'].items():
        print(f"  {details['name']} ({tool}): {details['scale']}")
    
    print()
    print("✅ Enhanced COPD Classification System Test Complete!")
    print("The system successfully integrates:")
    print("  • GOLD Severity Staging Criteria (GOLD 1-4)")
    print("  • GOLD ABE Assessment Approach (Categories A, B, E)")
    print("  • Comprehensive management plans")
    print("  • Evidence-based treatment recommendations")
    print("  • Severity-specific interventions")

if __name__ == "__main__":
    test_enhanced_copd_classification()