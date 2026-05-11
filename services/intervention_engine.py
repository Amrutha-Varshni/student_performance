def generate_intervention(data):

    recommendations = []

    if data['studytime'] < 2:
        recommendations.append(
            "Increase weekly study hours."
        )

    if data['absences'] > 10:
        recommendations.append(
            "Improve attendance consistency."
        )

    if data['G1'] < 10:
        recommendations.append(
            "Focus on foundational concepts."
        )

    if data['internet'] == 0:
        recommendations.append(
            "Provide internet-based learning support."
        )

    if len(recommendations) == 0:
        recommendations.append(
            "Maintain current academic strategy."
        )

    return recommendations