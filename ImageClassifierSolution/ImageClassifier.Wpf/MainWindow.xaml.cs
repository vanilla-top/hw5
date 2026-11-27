using System;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media.Imaging;
using ImageClassifier.Core;
using Microsoft.Win32;

namespace ImageClassifier.Wpf;

public partial class MainWindow : Window
{
    private readonly ImagePredictionService? _predictionService;

    public MainWindow()
    {
        InitializeComponent();
        var modelPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "imageClassifier.zip");
        if (!File.Exists(modelPath))
        {
            ResultText.Text = "Модель не найдена. Сначала запустите ImageClassificationDemo (обучение).";
            return;
        }
        _predictionService = new ImagePredictionService(modelPath);
    }

    private async void OnSelectImage_Click(object sender, RoutedEventArgs e)
    {
        if (_predictionService == null)
        {
            ResultText.Text = "Модель не загружена. Обучите её, запустив ImageClassificationDemo.";
            return;
        }

        var dialog = new OpenFileDialog
        {
            Filter = "Изображения (*.jpg;*.png)|*.jpg;*.png|Все файлы (*.*)|*.*"
        };
        if (dialog.ShowDialog() != true) return;

        PreviewImage.Source = new BitmapImage(new Uri(dialog.FileName));
        ResultText.Text = "Анализ...";
        try
        {
            var result = await Task.Run(() => _predictionService.Predict(dialog.FileName));
            ResultText.Text = $"Модель думает, что это: {result.PredictedLabel}";
        }
        catch (Exception ex)
        {
            ResultText.Text = $"Ошибка: {ex.Message}";
        }
    }
}
