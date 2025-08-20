import openai
import json
import logging
from config import OPENAI_API_KEY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMIntegrator:
    def __init__(self):
        if not OPENAI_API_KEY:
            logger.warning("OpenAI API key not found in environment variables")
            self.client = None
            return
        
        try:
            # Method 1: Try standard initialization
            self.client = openai.OpenAI(api_key=OPENAI_API_KEY)
            logger.info("OpenAI client initialized successfully")
            
        except Exception as e1:
            logger.warning(f"Standard initialization failed: {e1}")
            
            try:
                # Method 2: Try with custom http client to avoid proxy issues
                import httpx
                http_client = httpx.Client()
                self.client = openai.OpenAI(api_key=OPENAI_API_KEY, http_client=http_client)
                logger.info("OpenAI client initialized with custom http client")
                
            except Exception as e2:
                logger.warning(f"Custom http client failed: {e2}")
                
                try:
                    # Method 3: Try setting environment variable and basic init
                    import os
                    os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY
                    self.client = openai.OpenAI()
                    logger.info("OpenAI client initialized via environment variable")
                    
                except Exception as e3:
                    logger.error(f"All initialization methods failed. Last error: {e3}")
                    self.client = None
                    logger.warning("OpenAI client disabled - using fallback mode")
    
    def _make_api_call(self, messages, max_tokens=1000, temperature=0.3):
        """Make API call using modern OpenAI client"""
        if self.client is None:
            return "OpenAI client is not available. API integration is disabled due to initialization issues."
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {e}")
            return f"Error generating interpretation: {e}"
    
    def interpret_ml_results(self, ml_results, feature_values=None, feature_names=None):
        """Interpret traditional ML model results"""
        
        # Prepare context about the models and their performance
        context = "Traditional Machine Learning Model Results for COPD Diagnosis:\n\n"
        
        for model_name, results in ml_results.items():
            context += f"{model_name.upper()}:\n"
            
            # Handle accuracy formatting
            accuracy = results['accuracy']
            if isinstance(accuracy, (int, float)) and accuracy != 'N/A':
                context += f"- Accuracy: {accuracy:.3f}\n"
            else:
                context += f"- Accuracy: {accuracy}\n"
            
            # Handle ROC-AUC formatting
            roc_auc = results['roc_auc']
            if isinstance(roc_auc, (int, float)) and roc_auc != 'N/A':
                context += f"- ROC-AUC: {roc_auc:.3f}\n"
            else:
                context += f"- ROC-AUC: {roc_auc}\n"
            if 'predictions' in results:
                prediction = "COPD Positive" if results['predictions'][0] == 1 else "COPD Negative"
                confidence = max(results['probabilities'][0]) if 'probabilities' in results else 0
                context += f"- Prediction: {prediction} (Confidence: {confidence*100:.1f}%)\n"
            context += "\n"
        
        # Add feature information if available
        if feature_values and feature_names:
            context += "Patient Clinical Data:\n"
            for name, value in zip(feature_names, feature_values):
                context += f"- {name}: {value:.2f}\n"
        
        prompt = f"""
        As a medical AI assistant, please analyze the following COPD diagnosis results from multiple machine learning models. 
        Provide a comprehensive interpretation that a healthcare professional could understand and use.

        {context}

        Please provide:
        1. A summary of the consensus among models
        2. The confidence level in the diagnosis
        3. Key factors that may have influenced the prediction
        4. Recommendations for further clinical evaluation
        5. Any limitations or considerations

        Keep the response professional, clear, and actionable for healthcare providers.
        """
        
        messages = [
            {"role": "system", "content": "You are a medical AI assistant specializing in respiratory medicine and COPD diagnosis. Provide clear, professional interpretations of diagnostic results."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=1000, temperature=0.3)
    
    def interpret_cnn_results(self, cnn_results, image_path=None):
        """Interpret CNN model results"""
        
        context = "Chest X-Ray Analysis Results for COPD Diagnosis:\n\n"
        
        for model_name, results in cnn_results.items():
            context += f"{model_name.upper()}:\n"
            
            # Handle test accuracy formatting
            test_accuracy = results['test_accuracy']
            if isinstance(test_accuracy, (int, float)):
                context += f"- Test Accuracy: {test_accuracy:.3f}\n"
            else:
                context += f"- Test Accuracy: {test_accuracy}\n"
            
            # Handle test AUC formatting
            test_auc = results['test_auc']
            if isinstance(test_auc, (int, float)):
                context += f"- Test AUC: {test_auc:.3f}\n"
            else:
                context += f"- Test AUC: {test_auc}\n"
            
            # Handle test precision formatting
            test_precision = results['test_precision']
            if isinstance(test_precision, (int, float)):
                context += f"- Test Precision: {test_precision:.3f}\n"
            else:
                context += f"- Test Precision: {test_precision}\n"
            
            # Handle test recall formatting
            test_recall = results['test_recall']
            if isinstance(test_recall, (int, float)):
                context += f"- Test Recall: {test_recall:.3f}\n"
            else:
                context += f"- Test Recall: {test_recall}\n"
            
            context += "\n"
        
        if image_path:
            context += f"Analyzed Image: {image_path}\n\n"
        
        prompt = f"""
        As a radiologist AI assistant, please analyze the following chest X-ray COPD diagnosis results from multiple deep learning models.
        Provide a comprehensive interpretation suitable for healthcare professionals.

        {context}

        Please provide:
        1. Overall diagnostic confidence assessment
        2. Interpretation of the radiological findings
        3. Consistency analysis across different CNN architectures
        4. Clinical recommendations based on the imaging results
        5. Suggested follow-up imaging or clinical tests
        6. Limitations of the AI analysis

        Frame your response as a radiological report that could assist clinicians in patient care decisions.
        """
        
        messages = [
            {"role": "system", "content": "You are a radiologist AI assistant specializing in chest imaging and respiratory diseases. Provide professional radiological interpretations."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=1200, temperature=0.3)
    
    def generate_combined_report(self, ml_results, cnn_results, patient_data=None, image_path=None):
        """Generate a comprehensive report combining both ML and CNN results"""
        
        # Prepare comprehensive context
        context = "Comprehensive COPD Diagnostic Analysis\n"
        context += "=" * 50 + "\n\n"
        
        # ML Results Section
        context += "CLINICAL DATA ANALYSIS (Traditional ML Models):\n"
        context += "-" * 45 + "\n"
        best_ml_accuracy = 0
        best_ml_model = ""
        
        for model_name, results in ml_results.items():
            context += f"{model_name.upper()}:\n"
            
            # Handle accuracy formatting
            accuracy = results['accuracy']
            if isinstance(accuracy, (int, float)):
                context += f"  • Accuracy: {accuracy:.3f}\n"
                if accuracy > best_ml_accuracy:
                    best_ml_accuracy = accuracy
                    best_ml_model = model_name
            else:
                context += f"  • Accuracy: {accuracy}\n"
            
            # Handle ROC-AUC formatting
            roc_auc = results['roc_auc']
            if isinstance(roc_auc, (int, float)):
                context += f"  • ROC-AUC: {roc_auc:.3f}\n"
            else:
                context += f"  • ROC-AUC: {roc_auc}\n"
            
            context += "\n"
        
        # CNN Results Section  
        context += "CHEST X-RAY ANALYSIS (CNN Models):\n"
        context += "-" * 35 + "\n"
        best_cnn_auc = 0
        best_cnn_model = ""
        
        for model_name, results in cnn_results.items():
            context += f"{model_name.upper()}:\n"
            
            # Handle accuracy formatting
            test_accuracy = results['test_accuracy']
            if isinstance(test_accuracy, (int, float)):
                context += f"  • Accuracy: {test_accuracy:.3f}\n"
            else:
                context += f"  • Accuracy: {test_accuracy}\n"
            
            # Handle AUC formatting
            test_auc = results['test_auc']
            if isinstance(test_auc, (int, float)):
                context += f"  • AUC: {test_auc:.3f}\n"
                if test_auc > best_cnn_auc:
                    best_cnn_auc = test_auc
                    best_cnn_model = model_name
            else:
                context += f"  • AUC: {test_auc}\n"
            
            # Handle precision formatting
            test_precision = results['test_precision']
            if isinstance(test_precision, (int, float)):
                context += f"  • Precision: {test_precision:.3f}\n"
            else:
                context += f"  • Precision: {test_precision}\n"
            
            # Handle recall formatting
            test_recall = results['test_recall']
            if isinstance(test_recall, (int, float)):
                context += f"  • Recall: {test_recall:.3f}\n"
            else:
                context += f"  • Recall: {test_recall}\n"
            
            context += "\n"
        
        # Patient data if available
        if patient_data:
            context += "PATIENT CLINICAL PARAMETERS:\n"
            context += "-" * 30 + "\n"
            for key, value in patient_data.items():
                context += f"  • {key}: {value}\n"
            context += "\n"
        
        # Handle best model display
        if best_ml_model and isinstance(best_ml_accuracy, (int, float)):
            context += f"Best performing ML model: {best_ml_model} (Accuracy: {best_ml_accuracy:.3f})\n"
        elif best_ml_model:
            context += f"Best performing ML model: {best_ml_model}\n"
        
        if best_cnn_model and isinstance(best_cnn_auc, (int, float)):
            context += f"Best performing CNN model: {best_cnn_model} (AUC: {best_cnn_auc:.3f})\n"
        elif best_cnn_model:
            context += f"Best performing CNN model: {best_cnn_model}\n"
        
        prompt = f"""
        As a senior pulmonologist with expertise in AI-assisted diagnostics, provide a comprehensive clinical assessment 
        based on the following multi-modal COPD diagnostic analysis.

        {context}

        Please structure your response as a formal medical report with the following sections:

        1. **EXECUTIVE SUMMARY**
           - Overall diagnostic confidence
           - Primary recommendation

        2. **CLINICAL DATA INTERPRETATION**
           - Analysis of traditional ML model results
           - Key clinical markers assessment

        3. **RADIOLOGICAL FINDINGS**
           - CNN model analysis interpretation
           - Imaging-based diagnostic indicators

        4. **INTEGRATED ASSESSMENT**
           - Consensus between clinical and imaging data
           - Confidence level in diagnosis
           - Risk stratification

        5. **CLINICAL RECOMMENDATIONS**
           - Immediate next steps
           - Follow-up requirements
           - Treatment considerations

        6. **LIMITATIONS AND CAVEATS**
           - AI model limitations
           - Need for clinical correlation

        Make this report actionable for clinical decision-making while maintaining appropriate medical caution.
        """
        
        messages = [
            {"role": "system", "content": "You are a senior pulmonologist with extensive experience in COPD diagnosis and AI-assisted medical decision making. Provide comprehensive, clinically relevant assessments."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=2000, temperature=0.2)
    
    def explain_model_performance(self, model_results, model_type="ML"):
        """Generate explanation of model performance for educational purposes"""
        
        context = f"Model Performance Analysis - {model_type} Models for COPD Diagnosis\n\n"
        
        for model_name, results in model_results.items():
            context += f"{model_name}:\n"
            if model_type == "ML":
                # Handle ML metrics
                accuracy = results.get('accuracy', 'N/A')
                if isinstance(accuracy, (int, float)) and accuracy != 'N/A':
                    context += f"- Accuracy: {accuracy:.3f}\n"
                else:
                    context += f"- Accuracy: {accuracy}\n"
                
                roc_auc = results.get('roc_auc', 'N/A')
                if isinstance(roc_auc, (int, float)) and roc_auc != 'N/A':
                    context += f"- ROC-AUC: {roc_auc:.3f}\n"
                else:
                    context += f"- ROC-AUC: {roc_auc}\n"
            else:  # CNN
                # Handle CNN metrics
                test_accuracy = results.get('test_accuracy', 'N/A')
                if isinstance(test_accuracy, (int, float)) and test_accuracy != 'N/A':
                    context += f"- Accuracy: {test_accuracy:.3f}\n"
                else:
                    context += f"- Accuracy: {test_accuracy}\n"
                
                test_auc = results.get('test_auc', 'N/A')
                if isinstance(test_auc, (int, float)) and test_auc != 'N/A':
                    context += f"- AUC: {test_auc:.3f}\n"
                else:
                    context += f"- AUC: {test_auc}\n"
                
                test_precision = results.get('test_precision', 'N/A')
                if isinstance(test_precision, (int, float)) and test_precision != 'N/A':
                    context += f"- Precision: {test_precision:.3f}\n"
                else:
                    context += f"- Precision: {test_precision}\n"
                
                test_recall = results.get('test_recall', 'N/A')
                if isinstance(test_recall, (int, float)) and test_recall != 'N/A':
                    context += f"- Recall: {test_recall:.3f}\n"
                else:
                    context += f"- Recall: {test_recall}\n"
            context += "\n"
        
        prompt = f"""
        Provide an educational explanation of the following model performance metrics for COPD diagnosis.
        Explain what these metrics mean in the context of medical diagnosis and which models perform best.

        {context}

        Please explain:
        1. What each metric means in medical terms
        2. Which models perform best and why
        3. The trade-offs between different metrics (e.g., precision vs recall in medical diagnosis)
        4. How to interpret these results for clinical use
        5. Limitations and considerations

        Make this accessible to both technical and medical audiences.
        """
        
        messages = [
            {"role": "system", "content": "You are an AI/ML educator specializing in medical applications. Explain complex metrics in clear, accessible terms."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=1500, temperature=0.4)
    
    def classify_gold_abe(self, clinical_features, clinical_results):
        """Classify patient using comprehensive GOLD ABE system based on clinical data"""
        if not clinical_features or len(clinical_features) < 7:
            return "Insufficient data for GOLD classification"
        
        # Extract key parameters (based on config.ESSENTIAL_FEATURES order)
        # ['AGE', 'PACKHX', 'FEV1', 'FEV1PRED', 'FVC', 'FVCPRED', 'CAT', 'HAD', 'SGRQ', 'GENDER', 'SMOKING']
        fev1_pred = clinical_features[3] if len(clinical_features) > 3 else 0  # FEV1 Predicted %
        cat_score = clinical_features[6] if len(clinical_features) > 6 else 0  # CAT score
        
        # Get COPD prediction confidence from clinical results
        copd_probability = 0
        if clinical_results:
            for result in clinical_results.values():
                if 'probabilities' in result:
                    copd_probability = result['probabilities'][1]  # COPD probability
                    break
        
        # First check if COPD is present (probability > 0.5)
        if copd_probability <= 0.5:
            return "No COPD Classification - Negative Test"
        
        # GOLD Severity Staging Criteria (based on FEV1 % predicted)
        # Assume post-bronchodilator FEV1/FVC < 0.70 is met if COPD is predicted
        severity_stage = ""
        if fev1_pred >= 80:
            severity_stage = "GOLD 1 - Mild COPD"
        elif fev1_pred >= 50:
            severity_stage = "GOLD 2 - Moderate COPD"
        elif fev1_pred >= 30:
            severity_stage = "GOLD 3 - Severe COPD"
        elif fev1_pred < 30:
            severity_stage = "GOLD 4 - Very Severe COPD"
        else:
            severity_stage = "GOLD Stage - Undetermined"
        
        # GOLD ABE Assessment Approach
        # Symptoms evaluation using CAT scale (mMRC not available in our dataset)
        # Exacerbations: Use COPD probability as proxy for exacerbation risk
        
        abe_group = ""
        # Group classification based on symptoms and exacerbation risk
        if copd_probability > 0.8:  # High risk (proxy for frequent exacerbations)
            abe_group = "Category E"
        elif cat_score >= 10:  # High symptoms, low exacerbation risk
            abe_group = "Category B"
        else:  # Low symptoms, low exacerbation risk
            abe_group = "Category A"
        
        # Combine severity staging and ABE classification
        return f"{severity_stage}, {abe_group}"
    
    def generate_management_plan(self, gold_classification, clinical_features, clinical_results):
        """Generate comprehensive management plan based on GOLD Severity and ABE classification"""
        
        # Parse combined classification (e.g., "GOLD 3 - Severe COPD, Category B")
        if "No COPD Classification" in gold_classification:
            category = "No COPD"
            severity = "None"
        else:
            # Extract severity and ABE category
            parts = gold_classification.split(", ")
            severity = parts[0] if len(parts) > 0 else "GOLD Stage - Undetermined"
            category = parts[1] if len(parts) > 1 else "Category A"
        
        # Base management plans by ABE Category
        management_plans = {
            "No COPD": {
                "description": "No COPD detected - negative test results",
                "bronchodilator": "No bronchodilator therapy indicated",
                "maintenance": "Monitor for symptom development, consider other respiratory conditions",
                "lifestyle": "General respiratory health maintenance, smoking cessation if applicable",
                "monitoring": "Annual wellness checks, monitor for respiratory symptoms",
                "followup": "Routine care, return if symptoms develop",
                "recommendations": "Continue current health maintenance, annual check-ups"
            },
            "Category A": {
                "description": "Low symptom burden (CAT < 10), infrequent exacerbations",
                "bronchodilator": "Short-acting bronchodilator (SABA or SAMA) as needed for symptoms",
                "maintenance": "Consider long-acting bronchodilator (LABA or LAMA) if symptoms persist",
                "lifestyle": "Quitting smoking if smoker, avoiding lung irritants, regular exercise (30 min, 3-4x/week), antibiotics for infections",
                "monitoring": "Annual spirometry, symptom assessment with CAT/mMRC",
                "followup": "Every 6-12 months or as needed",
                "recommendations": "Focus on prevention and lifestyle modifications"
            },
            "Category B": {
                "description": "High symptom burden (CAT ≥ 10), infrequent exacerbations", 
                "bronchodilator": "Long-acting bronchodilator (LABA or LAMA) as first-line therapy",
                "maintenance": "LABA/LAMA combination if inadequate response to single agent, inhaled steroids if needed",
                "lifestyle": "Pulmonary rehabilitation, smoking cessation, bronchodilator inhalers, vaccinations (flu, pneumonia, COVID-19), exercise training",
                "monitoring": "Regular symptom assessment (CAT/mMRC), spirometry every 6-12 months",
                "followup": "Every 3-6 months, more frequent if symptoms worsen",
                "recommendations": "Optimize bronchodilator therapy, pulmonary rehabilitation program"
            },
            "Category E": {
                "description": "Frequent or severe exacerbations (≥2 moderate or ≥1 severe per year)",
                "bronchodilator": "LABA/LAMA combination as preferred initial treatment",
                "maintenance": "Consider adding ICS if eosinophil count ≥300 cells/μL or asthma history, Roflumilast if FEV1 <50% with chronic bronchitis",
                "additional": "Azithromycin if continued exacerbations, exacerbation action plan, consider lung volume reduction surgery for severe cases",
                "lifestyle": "Smoking cessation, pulmonary rehabilitation, vaccinations, long-term oxygen therapy if indicated",
                "monitoring": "Regular exacerbation tracking, spirometry every 3-6 months, eosinophil monitoring, oxygen saturation",
                "followup": "Every 2-3 months, urgent care access for exacerbations",
                "recommendations": "Intensive exacerbation prevention, consider specialist referral"
            }
        }
        
        # Get base plan
        base_plan = management_plans.get(category, management_plans["Category A"])
        
        # Add severity-specific recommendations
        severity_additions = {
            "GOLD 1 - Mild COPD": {
                "severity_note": "Mild airflow limitation - patient may be unaware of problem",
                "specific_recommendations": "Focus on smoking cessation and prevention of progression"
            },
            "GOLD 2 - Moderate COPD": {
                "severity_note": "Moderate airflow limitation - increased mucus, cough, and breathlessness",
                "specific_recommendations": "Bronchodilator therapy optimization, pulmonary rehabilitation consideration"
            },
            "GOLD 3 - Severe COPD": {
                "severity_note": "Severe airflow limitation - significantly impacts quality of life",
                "specific_recommendations": "Comprehensive bronchodilator therapy, pulmonary rehabilitation, oxygen therapy assessment"
            },
            "GOLD 4 - Very Severe COPD": {
                "severity_note": "Very severe airflow limitation - life-threatening exacerbations possible",
                "specific_recommendations": "Maximal medical therapy, long-term oxygen therapy, surgical options (lung transplant, volume reduction)"
            }
        }
        
        # Combine base plan with severity-specific additions
        final_plan = base_plan.copy()
        if severity in severity_additions:
            final_plan.update(severity_additions[severity])
        
        return final_plan
    
    def interpret_combined_results(self, combined_analysis):
        """Generate comprehensive interpretation of both clinical and imaging results with GOLD classification"""
        
        clinical_results = combined_analysis.get('clinical_results', {})
        imaging_results = combined_analysis.get('imaging_results', {})
        clinical_features = combined_analysis.get('clinical_features', [])
        image_name = combined_analysis.get('image_name', 'chest CT scan/X-ray')
        
        # Build comprehensive context
        context = "COMPREHENSIVE COPD DIAGNOSTIC ANALYSIS\n"
        context += "=" * 50 + "\n\n"
        
        # Clinical analysis section
        context += "CLINICAL DATA ANALYSIS:\n"
        context += "-" * 25 + "\n"
        
        for model_name, result in clinical_results.items():
            diagnosis = "COPD Positive" if result['prediction'] == 1 else "COPD Negative"
            confidence = max(result['probabilities'])
            prob_normal = result['probabilities'][0]
            prob_copd = result['probabilities'][1]
            
            context += f"MLP Clinical Model:\n"
            context += f"  • Prediction: {diagnosis}\n"
            context += f"  • Confidence: {confidence*100:.1f}%\n"
            context += f"  • Probability COPD Negative: {prob_normal*100:.1f}%\n"
            context += f"  • Probability COPD Positive: {prob_copd*100:.1f}%\n"
            if isinstance(result.get('accuracy'), float):
                context += f"  • Model Accuracy: {result['accuracy']:.3f}\n"
                context += f"  • Model ROC-AUC: {result['roc_auc']:.3f}\n"
            context += "\n"
        
        # Clinical features context (if available)
        if clinical_features:
            feature_names = ['Age', 'Pack History', 'FEV1', 'FEV1 Predicted %', 
                           'FVC', 'FVC Predicted %', 'CAT Score', 'HAD Score', 'SGRQ Score', 'Gender', 'Smoking Status']
            context += "Clinical Parameters:\n"
            for i, value in enumerate(clinical_features):
                if i < len(feature_names):
                    context += f"  • {feature_names[i]}: {value}\n"
            context += "\n"
        
        # Imaging analysis section
        context += "RADIOLOGICAL ANALYSIS:\n"
        context += "-" * 22 + "\n"
        
        for model_name, result in imaging_results.items():
            diagnosis = "COPD Positive" if result['prediction'] == 1 else "COPD Negative"
            score = result['prediction_score']
            
            context += f"{model_name.replace('_', ' ').title()} Model:\n"
            context += f"  • Prediction: {diagnosis}\n"
            context += f"  • Prediction Score: {score:.3f}\n"
            context += f"  • Confidence: {result['confidence']*100:.1f}%\n"
            context += "\n"
        
        context += f"Image analyzed: {image_name or 'Chest CT scan/X-ray'}\n\n"
        
        # Agreement analysis
        clinical_prediction = list(clinical_results.values())[0]['prediction'] if clinical_results else None
        imaging_predictions = [result['prediction'] for result in imaging_results.values()] if imaging_results else []
        
        if clinical_prediction is not None and imaging_predictions:
            imaging_consensus = 1 if sum(imaging_predictions) > len(imaging_predictions) / 2 else 0
            agreement = "CONCORDANT" if clinical_prediction == imaging_consensus else "DISCORDANT"
            context += f"Clinical-Imaging Agreement: {agreement}\n\n"
        
        # Add GOLD ABE Classification
        gold_classification = self.classify_gold_abe(clinical_features, clinical_results)
        management_plan = self.generate_management_plan(gold_classification, clinical_features, clinical_results)
        
        context += f"GOLD ABE CLASSIFICATION: {gold_classification}\n"
        context += f"Classification Description: {management_plan['description']}\n\n"
        
        prompt = f"""
        As a senior pulmonologist and radiologist with expertise in GOLD 2023 guidelines, provide a comprehensive diagnostic assessment 
        based on this multi-modal COPD analysis combining clinical data and chest CT scan/X-ray findings.

        {context}

        **GOLD 2023 COPD CLASSIFICATION KNOWLEDGE:**
        
        GOLD Severity Staging Criteria (based on post-bronchodilator FEV1 % predicted):
        - GOLD 1 (Mild): FEV1 ≥ 80% - Patient may be unaware, focus on smoking cessation
        - GOLD 2 (Moderate): FEV1 50-79% - Increased mucus, cough, breathlessness 
        - GOLD 3 (Severe): FEV1 30-49% - Significantly impacts quality of life
        - GOLD 4 (Very Severe): FEV1 < 30% - Life-threatening, maximal therapy needed

        GOLD ABE Assessment Approach:
        - Category A: Low symptoms (CAT < 10), infrequent exacerbations
        - Category B: High symptoms (CAT ≥ 10), infrequent exacerbations  
        - Category E: Frequent/severe exacerbations (≥2 moderate or ≥1 severe/year)

        Please structure your response as a detailed medical report with these sections:

        1. **EXECUTIVE SUMMARY**
           - Overall diagnostic impression with complete GOLD classification
           - Level of diagnostic confidence
           - Primary clinical recommendation

        2. **CLINICAL ASSESSMENT**
           - Interpretation of pulmonary function parameters (FEV1, FVC)
           - Analysis of symptom scores (CAT, SGRQ) and patient history
           - Clinical risk factors assessment

        3. **RADIOLOGICAL INTERPRETATION**
           - AI-based chest CT scan/X-ray analysis findings
           - Radiological indicators consistent/inconsistent with COPD
           - Imaging-based severity assessment

        4. **INTEGRATED DIAGNOSIS**
           - Synthesis of clinical and imaging findings
           - Assessment of clinical-radiological correlation
           - Diagnostic confidence level and rationale
           - Complete GOLD Classification: {gold_classification}

        5. **COMPREHENSIVE MANAGEMENT PLAN** (Based on GOLD 2023 Guidelines)
           - Severity-specific considerations: {management_plan.get('severity_note', 'Standard approach')}
           - Bronchodilator therapy: {management_plan.get('bronchodilator', 'Not specified')}
           - Maintenance treatment: {management_plan.get('maintenance', 'Not specified')}
           - Additional therapy: {management_plan.get('additional', 'None indicated')}
           - Lifestyle interventions: {management_plan.get('lifestyle', 'Standard recommendations')}
           - Monitoring requirements: {management_plan.get('monitoring', 'Standard monitoring')}
           - Follow-up schedule: {management_plan.get('followup', 'As clinically indicated')}
           - Specific recommendations: {management_plan.get('specific_recommendations', 'Standard care')}

        6. **CLINICAL RECOMMENDATIONS**
           - Immediate diagnostic or therapeutic actions
           - Additional testing if indicated
           - Treatment initiation guidance based on GOLD category

        7. **LIMITATIONS AND DISCLAIMERS**
           - AI model limitations
           - Need for clinical correlation
           - Recommendations for physician review

        Provide actionable clinical insights while maintaining appropriate medical caution.
        Emphasize the importance of physician oversight in final diagnostic decisions.
        Include specific GOLD 2023 severity staging and ABE classification guidance throughout your recommendations.
        """
        
        messages = [
            {"role": "system", "content": "You are a senior pulmonologist and radiologist with expertise in COPD diagnosis, AI-assisted diagnostics, and multi-modal medical analysis. Provide comprehensive, clinically sound assessments suitable for medical decision-making."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=2500, temperature=0.2)
    
    def analyze_model_performance(self, ml_performance_data, cnn_performance_data, clinical_results, imaging_results):
        """Analyze and interpret model performance metrics for both ML and CNN models"""
        
        context = "COMPREHENSIVE MODEL PERFORMANCE ANALYSIS\n"
        context += "=" * 50 + "\n\n"
        
        # ML Model Performance Analysis
        context += "TRADITIONAL ML MODEL PERFORMANCE:\n"
        context += "-" * 35 + "\n"
        
        if ml_performance_data:
            context += "Random Forest Clinical Model Metrics:\n"
            for metric, value in ml_performance_data.items():
                if value != 'N/A':
                    if isinstance(value, float):
                        context += f"  • {metric.replace('_', ' ').title()}: {value:.4f}\n"
                    else:
                        context += f"  • {metric.replace('_', ' ').title()}: {value}\n"
                else:
                    context += f"  • {metric.replace('_', ' ').title()}: {value}\n"
            context += "\n"
        
        # Current prediction results for ML
        if clinical_results:
            context += "Current Clinical Prediction Results:\n"
            for model_name, result in clinical_results.items():
                diagnosis = "COPD Positive" if result['prediction'] == 1 else "COPD Negative"
                confidence = max(result['probabilities'])
                context += f"  • Prediction: {diagnosis}\n"
                context += f"  • Confidence: {confidence*100:.1f}%\n"
                context += f"  • Probability Distribution: COPD Negative={result['probabilities'][0]*100:.1f}%, COPD Positive={result['probabilities'][1]*100:.1f}%\n"
            context += "\n"
        
        # CNN Model Performance Analysis
        context += "CNN MODEL PERFORMANCE:\n"
        context += "-" * 25 + "\n"
        
        if cnn_performance_data:
            for model_name, metrics in cnn_performance_data.items():
                context += f"{model_name.replace('_', ' ').title()} Model:\n"
                for metric, value in metrics.items():
                    context += f"  • {metric.replace('_', ' ').title()}: {value:.3f}\n"
                context += "\n"
        
        # Current prediction results for CNN
        if imaging_results:
            context += "Current Radiological Prediction Results:\n"
            for model_name, result in imaging_results.items():
                diagnosis = "COPD Positive" if result['prediction'] == 1 else "COPD Negative"
                context += f"{model_name.replace('_', ' ').title()} Model:\n"
                context += f"  • Prediction: {diagnosis}\n"
                context += f"  • Prediction Score: {result['prediction_score']:.3f}\n"
                context += f"  • Confidence: {result['confidence']*100:.1f}%\n"
            context += "\n"
        
        # Model reliability and agreement analysis
        if clinical_results and imaging_results:
            clinical_pred = list(clinical_results.values())[0]['prediction']
            imaging_preds = [result['prediction'] for result in imaging_results.values()]
            imaging_consensus = 1 if sum(imaging_preds) > len(imaging_preds) / 2 else 0
            agreement = "CONCORDANT" if clinical_pred == imaging_consensus else "DISCORDANT"
            context += f"Model Agreement Analysis: {agreement}\n"
            context += f"Clinical Model Prediction: {'COPD' if clinical_pred == 1 else 'Normal'}\n"
            context += f"Imaging Models Consensus: {'COPD' if imaging_consensus == 1 else 'Normal'}\n\n"
        
        prompt = f"""
        As a machine learning expert specializing in medical AI applications, analyze the following 
        model performance data for COPD diagnosis systems. Provide insights that would help 
        healthcare professionals understand the reliability and trustworthiness of these AI predictions.

        {context}

        Please provide a comprehensive analysis covering:

        1. **MODEL RELIABILITY ASSESSMENT**
           - Overall model performance evaluation
           - Strengths and weaknesses of each model type
           - Confidence levels in the predictions

        2. **PERFORMANCE METRICS INTERPRETATION**
           - What the accuracy, AUC, precision, and recall metrics mean in clinical context
           - Cross-validation results reliability (if available)
           - Model generalization capabilities

        3. **PREDICTION CONFIDENCE ANALYSIS**
           - How confident should clinicians be in these specific predictions?
           - Factors that increase or decrease prediction reliability
           - Uncertainty quantification

        4. **MODEL COMPARISON AND CONSENSUS**
           - Comparison between traditional ML and deep learning approaches
           - Agreement/disagreement analysis between clinical and imaging models
           - Which predictions to trust more and why

        5. **CLINICAL DECISION SUPPORT**
           - How these performance metrics translate to clinical utility
           - Recommendations for using these models in practice
           - When to seek additional confirmation or testing

        6. **LIMITATIONS AND CAUTIONS**
           - Model limitations that clinicians should be aware of
           - Scenarios where models might be less reliable
           - Importance of clinical correlation

        Focus on practical insights that help clinicians interpret and appropriately use these AI predictions.
        """
        
        messages = [
            {"role": "system", "content": "You are a machine learning expert with deep expertise in medical AI applications, model validation, and clinical decision support systems. Provide clear, actionable insights about AI model performance for healthcare professionals."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=2000, temperature=0.3)
    
    def generate_executive_diagnosis_summary(self, summary_data):
        """Generate a concise executive summary of the diagnosis combining all available data with GOLD classification"""
        
        clinical_results = summary_data.get('clinical_results', {})
        imaging_results = summary_data.get('imaging_results', {})
        clinical_features = summary_data.get('clinical_features', [])
        image_name = summary_data.get('image_name')
        feature_names = summary_data.get('feature_names', [])
        
        # Add GOLD ABE Classification to summary
        gold_classification = self.classify_gold_abe(clinical_features, clinical_results) if clinical_features else "Not available"
        management_plan = self.generate_management_plan(gold_classification, clinical_features, clinical_results) if gold_classification != "Not available" else {}
        
        # Build context for the summary
        context = "EXECUTIVE COPD DIAGNOSTIC SUMMARY\n"
        context += "=" * 40 + "\n\n"
        
        # Add GOLD Classification upfront
        if gold_classification != "Not available":
            context += f"GOLD ABE CLASSIFICATION: {gold_classification}\n"
            context += f"Description: {management_plan.get('description', 'Standard COPD management')}\n\n"
        
        # Clinical results summary
        if clinical_results:
            context += "CLINICAL ANALYSIS:\n"
            context += "-" * 18 + "\n"
            for model_name, result in clinical_results.items():
                diagnosis = "COPD Positive" if result['prediction'] == 1 else "COPD Negative"
                confidence = max(result['probabilities'])
                prob_normal = result['probabilities'][0]
                prob_copd = result['probabilities'][1]
                
                context += f"• Clinical Model Prediction: {diagnosis}\n"
                context += f"• Confidence Level: {confidence*100:.1f}%\n"
                context += f"• Probability COPD Negative: {prob_normal*100:.1f}%\n"
                context += f"• Probability COPD Positive: {prob_copd*100:.1f}%\n"
                
                if isinstance(result.get('accuracy'), float):
                    context += f"• Model Performance: Accuracy {result['accuracy']:.3f}, ROC-AUC {result['roc_auc']:.3f}\n"
                context += "\n"
            
            # Add clinical parameters if available
            if clinical_features and feature_names:
                context += "Key Clinical Parameters:\n"
                for i, value in enumerate(clinical_features):
                    if i < len(feature_names):
                        context += f"• {feature_names[i]}: {value}\n"
                context += "\n"
        
        # Imaging results summary
        if imaging_results:
            context += "RADIOLOGICAL ANALYSIS:\n"
            context += "-" * 22 + "\n"
            context += f"Image Analyzed: {image_name or 'Chest X-Ray'}\n"
            
            for model_name, result in imaging_results.items():
                diagnosis = "COPD Positive" if result['prediction'] == 1 else "COPD Negative"
                score = result['prediction_score']
                confidence = result['confidence']
                
                context += f"• {model_name.replace('_', ' ').title()}: {diagnosis} (Score: {score:.3f}, Confidence: {confidence*100:.1f}%)\n"
            
            # Calculate imaging consensus
            imaging_predictions = [result['prediction'] for result in imaging_results.values()]
            imaging_consensus = 1 if sum(imaging_predictions) > len(imaging_predictions) / 2 else 0
            consensus_diagnosis = "COPD" if imaging_consensus == 1 else "Normal"
            context += f"• Imaging Consensus: {consensus_diagnosis}\n\n"
        
        # Agreement analysis if both available
        if clinical_results and imaging_results:
            clinical_pred = list(clinical_results.values())[0]['prediction']
            imaging_preds = [result['prediction'] for result in imaging_results.values()]
            imaging_consensus = 1 if sum(imaging_preds) > len(imaging_preds) / 2 else 0
            agreement = clinical_pred == imaging_consensus
            
            context += "CONCORDANCE ANALYSIS:\n"
            context += "-" * 20 + "\n"
            context += f"Clinical-Imaging Agreement: {'CONCORDANT' if agreement else 'DISCORDANT'}\n"
            context += f"Clinical Prediction: {'COPD' if clinical_pred == 1 else 'Normal'}\n"
            context += f"Imaging Consensus: {'COPD' if imaging_consensus == 1 else 'Normal'}\n\n"
        
        prompt = f"""
        As a senior pulmonologist and AI diagnostics expert with expertise in GOLD 2023 guidelines, provide a concise executive summary 
        of this COPD diagnostic analysis with comprehensive GOLD classification. This summary should be clear, actionable, and suitable 
        for clinical decision-making.

        {context}

        **GOLD 2023 CLASSIFICATION REFERENCE:**
        
        Severity Staging (FEV1 % predicted):
        - GOLD 1 (Mild): ≥80% - Early intervention focus
        - GOLD 2 (Moderate): 50-79% - Symptom management priority  
        - GOLD 3 (Severe): 30-49% - Comprehensive therapy needed
        - GOLD 4 (Very Severe): <30% - Maximal treatment, consider surgery

        ABE Categories:
        - A: Low symptoms (CAT<10), low exacerbation risk
        - B: High symptoms (CAT≥10), low exacerbation risk
        - E: High exacerbation risk (≥2 moderate or ≥1 severe/year)

        Please provide a structured executive summary with:

        1. **DIAGNOSTIC IMPRESSION**
           - Primary diagnosis with confidence level
           - Complete GOLD Classification: {gold_classification}
           - Key supporting findings from clinical and imaging data

        2. **RISK ASSESSMENT**
           - Overall diagnostic confidence based on multi-modal analysis
           - Factors supporting or contradicting the diagnosis
           - Severity stratification and exacerbation risk assessment

        3. **CLINICAL SIGNIFICANCE**
           - What these findings mean for patient care and prognosis
           - Disease stage impact on quality of life and function
           - Expected disease trajectory and potential complications

        4. **EVIDENCE-BASED MANAGEMENT PLAN** (GOLD 2023 Guidelines)
           - Severity-specific considerations and interventions
           - Category-based bronchodilator therapy recommendations
           - Maintenance treatment options and escalation strategies
           - Lifestyle interventions and patient education priorities

        5. **MONITORING AND FOLLOW-UP**
           - Recommended monitoring schedule based on GOLD category
           - Key parameters to track (spirometry, symptoms, exacerbations)
           - When to escalate or modify therapy
           - Specialist referral indications

        6. **IMPORTANT CONSIDERATIONS**
           - AI model limitations and clinical correlation needs
           - Patient-specific factors affecting management
           - Quality of life considerations and shared decision-making

        Keep the summary concise but comprehensive, focusing on actionable clinical insights.
        Use professional medical language suitable for healthcare providers.
        Integrate both GOLD severity staging and ABE classification guidance throughout all recommendations.
        """
        
        messages = [
            {"role": "system", "content": "You are a senior pulmonologist with expertise in COPD diagnosis and AI-assisted medical decision making. Provide clear, professional diagnostic summaries that support clinical decision-making."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=1500, temperature=0.2)
    
    def answer_documentation_question(self, question, documentation_context=None):
        """Answer questions about the COPD Diagnosis Platform based on documentation"""
        
        # Comprehensive documentation context about the platform
        platform_documentation = """
        COPD DIAGNOSIS PLATFORM DOCUMENTATION CONTEXT
        =============================================
        
        ## Platform Overview
        The COPD Diagnosis Platform is a comprehensive AI-powered healthcare solution that combines:
        - Multi-Layer Perceptron (MLP) neural networks for clinical data analysis
        - Deep learning CNNs for chest CT/X-ray imaging analysis
        - Large language models (GPT-4) for medical interpretation and reporting
        - GOLD 2023 ABE classification system implementation
        - Multi-modal analysis combining clinical and imaging data
        
        ## Core Components
        1. **Data Processing Layer (src/ directory)**
           - data_preprocessor.py: Clinical data cleaning, feature selection, scaling
           - image_preprocessor.py: Chest X-ray image loading, preprocessing, augmentation
        
        2. **Machine Learning Layer**
           - traditional_ml_model.py: Advanced MLP neural networks (512, 256, 128, 64 neurons)
           - cnn_model.py: Custom CNN architectures and ResNet50 transfer learning
        
        3. **AI Integration Layer**
           - llm_integration.py: OpenAI GPT-4 integration for medical interpretation
        
        4. **Interface & Visualization**
           - streamlit_app.py: Complete web interface with 6 main sections
           - visualization.py: Interactive charts using Plotly
        
        ## Technical Implementation
        **MLP Neural Network Configuration:**
        - Architecture: 4 hidden layers (512, 256, 128, 64 neurons)
        - Activation: ReLU for non-linear transformations
        - Optimizer: Adam with custom parameters (beta_1=0.9, beta_2=0.999)
        - Regularization: Minimal L2 penalty (α=0.00001)
        - Training: Up to 5000 iterations with early stopping
        - Features: 11 essential clinical features (Age, Pack History, FEV1, etc.)
        
        **CNN Models:**
        - Custom CNN: 3 blocks with BatchNorm, MaxPool, Dropout
        - ResNet50 Transfer: Pre-trained ImageNet weights with custom head
        - Fine-tuning: Progressive unfreezing with lower learning rates
        
        ## Key Features
        - Real-time analysis of clinical data and chest CT/X-ray images
        - GOLD 2023 ABE classification (Groups A, B, E) with management plans
        - Multi-modal AI-powered diagnostic summaries
        - Interactive web interface with progress tracking
        - Professional medical report styling
        - Cross-validation and robust performance evaluation
        
        ## Data & Performance
        - Clinical Data: 101 patient records with 24 clinical variables
        - Image Data: 1,984 chest X-ray images (644 COPD, 1,340 normal)
        - Expected Performance: MLP 90-98% accuracy, CNN 82-90% accuracy
        - Training: Stratified splits, class balancing, early stopping
        
        ## GOLD 2023 ABE Classification
        - Group A: Low symptoms (CAT < 10), infrequent exacerbations
        - Group B: High symptoms (CAT ≥ 10), infrequent exacerbations
        - Group E: Frequent/severe exacerbations (≥1 severe or ≥2 moderate/year)
        - Management: Evidence-based bronchodilator therapy, lifestyle interventions
        
        ## Technology Stack
        - Python 3.8+, TensorFlow 2.15, scikit-learn 1.3
        - Streamlit 1.29, OpenAI API, xhtml2pdf
        - OpenCV, Plotly, pandas, numpy
        
        ## Usage Workflow
        1. Load/train MLP and CNN models using clinical and imaging data
        2. Enter patient clinical parameters and/or upload chest CT/X-ray
        3. Get AI-powered predictions with confidence scores
        4. Receive GOLD ABE classification and management recommendations
        5. Generate comprehensive diagnostic summaries with GPT-4
        
        ## Educational Value
        - Complete implementation of modern medical AI pipeline
        - Best practices for production-ready healthcare AI
        - Comprehensive documentation and tutorials
        - Reproducible research with standardized configuration
        
        ## Medical Disclaimers
        - Research and educational purposes only
        - All diagnostic decisions require qualified healthcare professionals
        - AI predictions must be validated by licensed medical practitioners
        - Platform enhances rather than replaces medical expertise
        """
        
        # Combine with any additional context provided
        full_context = platform_documentation
        if documentation_context:
            full_context += f"\n\nAdditional Context:\n{documentation_context}"
        
        prompt = f"""
        You are an AI assistant specialized in the COPD Diagnosis Platform documentation. 
        Answer the user's question based on the comprehensive platform documentation provided.
        
        Platform Documentation:
        {full_context}
        
        User Question: {question}
        
        Instructions:
        1. Provide accurate, helpful answers based solely on the documentation
        2. If the question is about technical implementation, include specific details
        3. If the question is about usage, provide step-by-step guidance
        4. If the question is about features, explain both capabilities and limitations
        5. If the information isn't in the documentation, clearly state this
        6. Keep answers concise but comprehensive
        7. Use technical language appropriate for the context (medical professionals, developers, researchers)
        8. Include relevant warnings or disclaimers when discussing medical applications
        
        Answer the question thoroughly and accurately:
        """
        
        messages = [
            {"role": "system", "content": "You are a knowledgeable AI assistant specializing in medical AI platforms, machine learning in healthcare, and the COPD Diagnosis Platform specifically. Provide accurate, helpful answers based on the platform documentation."},
            {"role": "user", "content": prompt}
        ]
        
        return self._make_api_call(messages, max_tokens=1200, temperature=0.3)
    
    def get_copd_classification_reference(self):
        """Get comprehensive COPD classification reference information"""
        
        reference = {
            "gold_severity_staging": {
                "description": "GOLD Severity Staging Criteria based on post-bronchodilator FEV1 % predicted",
                "criteria": {
                    "GOLD 1 - Mild COPD": {
                        "fev1_percent": "≥ 80%",
                        "symptoms": "May be unaware of problem, cough and phlegm prevalent",
                        "recommendations": [
                            "Quitting smoking if smoker",
                            "Avoiding lung irritants (air pollution, second-hand smoke)",
                            "Antibiotics to prevent infections and exacerbations",
                            "Regular exercise (30 minutes, 3-4 times per week)"
                        ]
                    },
                    "GOLD 2 - Moderate COPD": {
                        "fev1_percent": "50-79%",
                        "symptoms": "Increased mucus secretion, coughing, respiratory difficulties",
                        "recommendations": [
                            "Pulmonary rehabilitation",
                            "Smoking cessation",
                            "Bronchodilator inhalers",
                            "Inhaled or oral steroids",
                            "Oral medications like roflumilast",
                            "Vaccinations (flu, pneumonia, COVID-19)"
                        ]
                    },
                    "GOLD 3 - Severe COPD": {
                        "fev1_percent": "30-49%",
                        "symptoms": "Substantially impacts quality of life, difficult breathing, fatigue",
                        "recommendations": [
                            "All GOLD 2 recommendations plus:",
                            "Long-term oxygen therapy if blood oxygen levels low",
                            "More intensive pulmonary rehabilitation"
                        ]
                    },
                    "GOLD 4 - Very Severe COPD": {
                        "fev1_percent": "< 30%",
                        "symptoms": "Life-threatening exacerbations, severe quality of life impact",
                        "recommendations": [
                            "Long-acting inhaled bronchodilators (LAMAs and LABAs)",
                            "Phosphodiesterase-4 inhibitor (Roflumilast)",
                            "Pulmonary rehabilitation",
                            "Long-term oxygen therapy",
                            "Smoking cessation",
                            "Vaccinations",
                            "Lung volume reduction surgery, bullectomy, or lung transplantation"
                        ]
                    }
                }
            },
            "gold_abe_assessment": {
                "description": "GOLD ABE Assessment Approach based on symptoms and exacerbation history",
                "categories": {
                    "Category A": {
                        "symptoms": "Fewer symptoms (mMRC 0-1 or CAT < 10)",
                        "exacerbations": "0-1 exacerbations per year (not leading to hospitalization)",
                        "risk": "Low",
                        "management_focus": "Symptom relief with short-acting bronchodilators"
                    },
                    "Category B": {
                        "symptoms": "More symptoms (mMRC ≥ 2 or CAT ≥ 10)",
                        "exacerbations": "0-1 exacerbations per year (not leading to hospitalization)",
                        "risk": "Low",
                        "management_focus": "Long-acting bronchodilators for symptom control"
                    },
                    "Category E": {
                        "symptoms": "Any level of symptoms",
                        "exacerbations": "≥ 2 moderate or ≥ 1 severe exacerbations per year (leading to hospital admission)",
                        "risk": "High",
                        "management_focus": "Exacerbation prevention with intensive therapy"
                    }
                }
            },
            "assessment_tools": {
                "CAT": {
                    "name": "COPD Assessment Test",
                    "scale": "0-40 points",
                    "interpretation": {
                        "0-10": "Low impact",
                        "11-20": "Medium impact",
                        "21-30": "High impact",
                        "31-40": "Very high impact"
                    }
                },
                "mMRC": {
                    "name": "Modified Medical Research Council Dyspnea Scale",
                    "scale": "0-4 grades",
                    "interpretation": {
                        "0": "No breathlessness except with strenuous exercise",
                        "1": "Breathless when hurrying or walking up slight hill",
                        "2": "Walks slower than people of same age due to breathlessness",
                        "3": "Stops for breath after walking about 100 yards",
                        "4": "Too breathless to leave house or breathless when dressing"
                    }
                }
            },
            "combined_classification_example": {
                "description": "How to combine severity staging with ABE assessment",
                "example_1": {
                    "patient": "FEV1 <30%, mMRC score 2, 3 exacerbations in previous year",
                    "classification": "GOLD 4 (Very Severe), Category E"
                },
                "example_2": {
                    "patient": "FEV1 <30%, mMRC score 1, no exacerbations in previous year",
                    "classification": "GOLD 4 (Very Severe), Category A"
                }
            }
        }
        
        return reference