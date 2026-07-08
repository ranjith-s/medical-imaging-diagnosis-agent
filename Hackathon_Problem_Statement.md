

# **Problem Statement \#05: Autonomous Medical Imaging Diagnosis & Clinical Decision Agent**

## **Part 1: Objectives, Techniques, and Tools (Slide 1/4)**

### **Objective**

* Analyze chest X-ray images together with available patient metadata (Age, Sex, View Position) using Agentic AI.  
* Detect and localize pneumonia from chest X-rays using Deep Learning.  
* Generate an explainable clinical diagnostic report using evidence-based reasoning and Retrieval-Augmented Generation (RAG).  
* Verify the diagnosis through a Clinical Verifier Agent before Human-in-the-Loop approval.

### **Techniques**

* Vision Transformers (ViT) / CNN-based Chest X-ray Classification  
* Object Detection (Bounding Box Localization)  
* Retrieval-Augmented Generation (Medical RAG)  
* Multi-Agent Clinical Reasoning  
* Explainable AI (Grad-CAM)  
* Confidence Calibration  
* Clinical Verifier Agent  
* Human-in-the-Loop Review

### **Optional Bonus Techniques**

* Vision-Language Models  
* Medical Knowledge Graphs

### **Tools & Frameworks**

* PyTorch / TensorFlow / MONAI  
* OpenCV / MONAI  
* LangGraph / CrewAI  
* Llama 3.1 8B / Llama 3.2 3B  
* Qwen2.5 7B / 14B (4-bit Quantized)  
* FAISS / LangChain  
* SimpleITK / pydicom / nibabel  
* Streamlit  
* DeepEval / Phoenix / MLflow  
* *Note: Participants may choose alternative frameworks, libraries & models as per their preference.*

## **Part 2: Requirements, Challenges, and Outputs (Slide 2/4)**

### **Requirements**

* Analyze frontal chest X-ray images.  
* Detect pneumonia and localize abnormal lung regions.  
* Utilize available patient metadata (Age, Sex, View Position).  
* Retrieve supporting clinical evidence using RAG.  
* Generate explainable diagnostic reasoning.  
* Coordinate specialized AI agents for diagnosis, verification, and report generation.  
* Request clinician approval before issuing the final diagnosis.

### **Challenges**

* Achieving high recall while minimizing false negatives.  
* Producing Grad-CAM explanations aligned with lesion localization.  
* Grounding diagnostic reasoning using trusted medical evidence.  
* Running the complete pipeline within a 24 GB GPU budget.  
* Coordinating multiple AI agents while maintaining consistent decisions.

### **Final Output**

* Pneumonia Classification (Normal / Lung Opacity / Other Abnormality)  
* Lesion Localization (Bounding Box)  
* Explainable Heatmap (Grad-CAM)  
* AI-Generated Clinical Diagnostic Report  
* Confidence Score  
* Human Approval Report

### **Brownie Points**

* **Explainability Validation:** Grad-CAM alignment with ground-truth lesion localization.  
* **Evidence-Grounded Diagnosis:** Clinical recommendations supported by RAG and trusted medical guidelines.  
* **Full Local Deployment:** Fully offline solution running within the 24 GB GPU limit.

## **Part 3: Architecture Diagram Flow (Slide 3/4)**

The architecture is broken down into modular phases:  
**1\. Input Data**

* **Input:** Chest X-ray alongside Patient Metadata (Age, Sex, View Position).

**2\. AI Perception**

* **Image Preprocessing Agent (Node 1):** Handles Image Validation, Resize, Normalization, and Data Augmentation.  
* **Chest X-ray Analysis Agent (Node 2):** Utilizes CNN/ViT models to perform Classification and Lesion Detection.

**3\. Agentic Intelligence**

* **Explainability Agent (Node 3):** Generates Grad-CAM outputs.  
* **Patient Metadata Agent (Node 4):** Processes patient demographics and metadata.  
* **Multi-Agent Clinical Reasoning (Node 5):** Powered by LangGraph/CrewAI, coordinating a Diagnosis Agent, Evidence Agent, Verifier Agent, and Report Agent.

**4\. Knowledge & Verification**

* **Medical RAG Agent (Node 6):** Interfaces with ATS/IDSA Guidelines, Semantic Scholar, and a FAISS Knowledge Base.  
* **Clinical Verification Agent (Node 7):** Performs Evidence Validation and Confidence Calibration.

**5\. Human Oversight**

* **Human-in-the-Loop Approval (Node 9):** Provides a human checkpoint to either Approve or Revise the findings.  
* **Final Diagnostic Report (Node 10):** Outputs Pneumonia Classification, Lesion Bounding Box, Grad-CAM Heatmap, Confidence Score, Evidence-Based Recommendation, and Human Approval Status.

**6\. Evaluation & Benchmark**

* **Dataset:** RSNA Pneumonia Detection Challenge  
* **Metrics:** Accuracy, Precision, Recall, F1 Score, IoU, ECE  
* **Frameworks:** PyTorch, LangGraph, CrewAI, FAISS, LangChain  
* **Hardware:** NVIDIA GPU, 24 GB VRAM

## **Part 4: Datasets and Evaluation Guidelines (Slide 4/4)**

### **Data Sources**

| Status | Dataset | Purpose | Link |
| :---- | :---- | :---- | :---- |
| **Required** (Fixed Evaluation Set) | RSNA Pneumonia Detection Challenge | Chest X-ray pneumonia classification and lesion localization | [Kaggle Link](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge)  |
| **Optional** (Retrieval Only) | ATS/IDSA Community-Acquired Pneumonia Guidelines (2019) | Evidence retrieval for RAG-based clinical reasoning | [IDSA Link](https://www.idsociety.org/practice-guideline/community-acquired-pneumonia-cap-in-adults/)  |
| **Optional** (Retrieval Only) | Semantic Scholar API | Related literature retrieval and evidence grounding | [API Link](https://www.semanticscholar.org/product/api)  |

### **Evaluation Guidelines**

* The RSNA Pneumonia Detection Challenge serves as the fixed evaluation benchmark for all participating teams to ensure fair and reproducible comparison.  
* Teams should develop and evaluate their models using a consistent 70/15/15 Train/Validation/Test split (sorted by patientId with random\_state \= 42).  
* The ATS/IDSA Community-Acquired Pneumonia Guidelines and Semantic Scholar API may be used exclusively for Retrieval-Augmented Generation (RAG), evidence retrieval, and clinical reasoning, but they are not part of the evaluation dataset.  
* The final AI-Generated Clinical Diagnostic Report should be synthesized from the chest X-ray analysis, patient metadata, retrieved clinical evidence, and verifier agent, rather than by comparing against an input radiology report.