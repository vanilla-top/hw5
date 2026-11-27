using Microsoft.ML;

namespace ImageClassifier.Core;

public class ImagePredictionService
{
    private readonly MLContext _mlContext;
    private readonly ITransformer _model;
    private readonly PredictionEngine<ModelInput, ModelOutput> _predictionEngine;

    public ImagePredictionService(string modelPath)
    {
        _mlContext = new MLContext();
        _model = _mlContext.Model.Load(modelPath, out _);
        _predictionEngine = _mlContext.Model
            .CreatePredictionEngine<ModelInput, ModelOutput>(_model);
    }

    public ModelOutput Predict(string imagePath)
    {
        var input = new ModelInput
        {
            Image = File.ReadAllBytes(imagePath),
            ImagePath = imagePath,
            Label = string.Empty
        };
        return _predictionEngine.Predict(input);
    }
}
