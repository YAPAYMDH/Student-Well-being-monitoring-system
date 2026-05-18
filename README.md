# Student Well-being Monitoring System for Sri Lankan Schools Using Fitness Bands

Plymouth Index Number: 10953712  
Module: PUSL3190 Computing Individual Project  
Degree Programme: BSc (Hons) in Data Science  

## Project Overview

This project is a Student Well-being Monitoring System for Sri Lankan Schools. It is designed as a teacher-centred decision-support prototype that shows classroom well-being status using heart-rate-style data.

The original plan was to use Mi Band devices. However, direct Mi Band connection was not completed reliably in the final prototype. Therefore, the final demonstration uses live mock heart-rate data to prove that the real-time data pipeline, Firebase integration, Teacher Dashboard, Principal Dashboard, stress decision logic, and recommendation system work correctly.

## Main Features

- Live mock heart-rate data stream
- Firebase Realtime Database pipeline
- Streamlit Teacher Dashboard
- Principal Dashboard
- Student stress level decision logic
- Recommendation system
- WESAD-based machine learning experiment
- Rule-based HR decision logic

## How to Run

1. Install Python requirements:

```bash
pip install -r requirements.txt

```

2. Run the mock data generator:

```bash
python mock_data_generator.py
```

3. Run the dashboard:

```bash
streamlit run dashboard/app.py
```

## Important Note

This system is for educational decision support only. It is not a medical diagnosis tool.

Firebase private key files are not included in this repository for security reasons.
