using Microsoft.ML;
using Microsoft.ML.Vision;
using ImageClassifier.Core;

namespace ImageClassificationDemo;

public class ImageData
{
    public string ImagePath { get; set; } = string.Empty;
    public string Label { get; set; } = string.Empty;
}

class Program
{
    static IEnumerable<ImageData> LoadImagesFromDirectory(string folder)
    {
        if (!Directory.Exists(folder)) yield break;
        foreach (var file in Directory.GetFiles(folder, "*", SearchOption.AllDirectories))
        {
            var ext = Path.GetExtension(file).ToLowerInvariant();
            if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") continue;
            var label = Directory.GetParent(file)!.Name;
            yield return new ImageData { ImagePath = file, Label = label };
        }
    }

    static void Main()
    {
        var mlContext = new MLContext();

        var trainFolder = Path.Combine(Environment.CurrentDirectory, "assets", "train");
        var allData = LoadImagesFromDirectory(trainFolder).ToList();
        if (allData.Count == 0)
        {
            Console.WriteLine($"В папке {trainFolder} не найдено изображений.");
            Console.WriteLine("Добавьте фото в assets/train/{food,toy,appliance}/ и запустите снова.");
            return;
        }

        Console.WriteLine($"Загружено {allData.Count} изображений.");
        var dataView = mlContext.Data.LoadFromEnumerable(allData);

        var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);
        var trainData = split.TrainSet;
        var testData = split.TestSet;

        var options = new ImageClassificationTrainer.Options
        {
            FeatureColumnName = "Image",
            LabelColumnName = "LabelAsKey",
            Arch = ImageClassificationTrainer.Architecture.InceptionV3
        };

        var pipeline = mlContext.Transforms.Conversion
            .MapValueToKey("LabelAsKey", "Label")
            .Append(mlContext.Transforms.LoadRawImageBytes("Image", null, "ImagePath"))
            .Append(mlContext.MulticlassClassification.Trainers.ImageClassification(options))
            .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel", "PredictedLabel"));

        Console.WriteLine("Обучение модели...");
        var trainedModel = pipeline.Fit(trainData);

        const string modelPath = "imageClassifier.zip";
        mlContext.Model.Save(trainedModel, trainData.Schema, modelPath);
        Console.WriteLine($"Модель сохранена: {modelPath}");

        var predictions = trainedModel.Transform(testData);
        var metrics = mlContext.MulticlassClassification.Evaluate(
            predictions, labelColumnName: "LabelAsKey", predictedLabelColumnName: "PredictedLabel");
        Console.WriteLine($"MicroAccuracy: {metrics.MicroAccuracy:P2}");
        Console.WriteLine($"MacroAccuracy: {metrics.MacroAccuracy:P2}");
        Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());

        var firstTest = LoadImagesFromDirectory(
            Path.Combine(Environment.CurrentDirectory, "assets", "test")).FirstOrDefault();
        if (firstTest != null)
        {
            var service = new ImagePredictionService(modelPath);
            var result = service.Predict(firstTest.ImagePath);
            Console.WriteLine($"\nТест: {firstTest.ImagePath}");
            Console.WriteLine($"Предсказание: {result.PredictedLabel}");
        }
    }
}
