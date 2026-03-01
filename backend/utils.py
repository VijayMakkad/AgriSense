def irrigation_suggestion(humidity, crop_name):
    """
    Suggest irrigation based on humidity levels and crop type.
    """
    if humidity < 40:
        return "IRRIGATE", f"Low humidity detected ({humidity}%). It's recommended to irrigate the {crop_name} field."
    elif 40 <= humidity <= 70:
        return "MONITOR", f"Humidity is optimal for {crop_name}. Continue regular monitoring."
    else:
        return "NO ACTION", f"High humidity ({humidity}%). No irrigation required for {crop_name}."
