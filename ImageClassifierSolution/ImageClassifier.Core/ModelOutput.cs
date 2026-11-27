namespace ImageClassifier.Core;

public class ModelOutput
{
    public string ImagePath { get; set; } = string.Empty;
    public string PredictedLabel { get; set; } = string.Empty;
    public float[] Score { get; set; } = Array.Empty<float>();
}
