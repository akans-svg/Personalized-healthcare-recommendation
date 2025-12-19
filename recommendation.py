
def generate_recommendation(model, patient_data):
    pred = model.predict(patient_data)[0]

    if pred == 0:
        return "Healthy indicators detected. Maintain balanced diet and routine checkups."
    elif pred == 1:
        return "Moderate risk detected. Increase physical activity and improve nutrition."
    elif pred == 2:
        return "High risk detected. Medical consultation and lifestyle intervention advised."
    else:
        return "Critical indicators detected. Immediate medical attention recommended."
