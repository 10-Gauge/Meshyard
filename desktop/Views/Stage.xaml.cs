using System.Text.Json.Nodes;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Meshyard.Services;

namespace Meshyard.Views;

/// <summary>The middle of the window: the 3D view, what it shows and the paints it can wear.</summary>
public sealed partial class Stage : UserControl
{
    AppState? _state;
    MainWindow? _main;
    bool _settingPaint;

    /// <summary>Load the model again: preview, full or animated, and whether it goes to Blender.</summary>
    internal event Action<string, bool>? LoadWanted;
    internal event Action? PoseChanged;
    internal event Action? PaintChanged;

    public Stage() => InitializeComponent();

    public void Init(AppState state, MainWindow main)
    {
        _state = state;
        _main = main;
        state.SelectionChanged += t => _ = ShowTarget(t);
        state.Viewer.Picture += (record, paint, url) =>
        {
            if (state.Selected?.Asset?.Record != record) return;
            foreach (var p in Paints.Items.OfType<PaintItem>().Where(p => p.Id == (paint == "" ? "default" : paint))) p.SetPicture(state.Api.Url(url));
        };
    }

    async Task ShowTarget(Target? t)
    {
        Head.Visibility = t == null ? Visibility.Collapsed : Visibility.Visible;
        _settingPaint = true;
        Paints.ItemsSource = null;
        Strip.Visibility = Visibility.Collapsed;
        _settingPaint = false;
        Poses.Visibility = Visibility.Collapsed;
        if (t == null) return;
        NameText.Text = t.Name;
        MetaText.Text = t.Asset?.Line ?? t.Meta;
        var a = t.Asset;
        Actions.Visibility = a == null ? Visibility.Collapsed : Visibility.Visible;
        if (a == null) return;
        SideButton.Visibility = a.IsVehicle ? Visibility.Visible : Visibility.Collapsed;
        ShowHeart(a.Favorite);
        var ship = a.Category == "spaceships" ? Visibility.Visible : Visibility.Collapsed;
        GearToggle.Visibility = WeaponsToggle.Visibility = VtolToggle.Visibility = FlightToggle.Visibility = ship;
        FinsToggle.Visibility = a.IsOrdnance ? Visibility.Visible : Visibility.Collapsed;
        Poses.Visibility = ship == Visibility.Visible || a.IsOrdnance ? Visibility.Visible : Visibility.Collapsed;
        try
        {
            var d = await _state!.Api.GetAsync($"api/assets/{a.Id}/paints", ("channel", _state.Channel));
            if (_state.Selected != t) return;
            var items = d.Items("items").Select(p => new PaintItem(p, _state.Api)).ToList();
            if (items.Count == 0) return;
            _settingPaint = true;
            Paints.ItemsSource = items;
            Paints.SelectedIndex = 0;
            _settingPaint = false;
            PaintCount.Text = items.Count == 1 ? "Paint" : $"{items.Count} paints";
            PaintName.Text = items[0].Name;
            Strip.Visibility = Visibility.Visible;
        }
        catch { /* no paints: the strip stays hidden */ }
    }

    /// <summary>The paint picked in the strip, or "".</summary>
    internal string PaintId => Strip.Visibility == Visibility.Visible && Paints.SelectedItem is PaintItem p ? p.Id : "";
    internal string PaintTitle => PaintId is "" or "default" ? "" : ((PaintItem)Paints.SelectedItem).Name;

    void Paints_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_settingPaint || Paints.SelectedItem is not PaintItem p) return;
        PaintName.Text = p.Name;
        PaintChanged?.Invoke();
    }

    void ShowHeart(bool on)
    {
        HeartButton.IsChecked = on;
        HeartIcon.Glyph = on ? "\uEB52" : "\uEB51";
    }

    async void Heart_Click(object sender, RoutedEventArgs e)
    {
        var a = _state?.Selected?.Asset;
        if (a == null) return;
        var on = HeartButton.IsChecked == true;
        ShowHeart(on);
        a.Favorite = on;
        try
        {
            await _state!.Api.PostAsync("api/library/favorite", new JsonObject { ["record"] = a.Record, ["on"] = on });
            _main!.FavoritesChanged();
        }
        catch (Exception ex) { _main!.ShowError("Couldn't save the favorite", ex.Message); }
    }

    internal void ShowVariant(string variant) => DetailButton.Content = variant == "full" ? "Full detail" : "Preview";

    void Side_Click(object sender, RoutedEventArgs e) { if (_state?.Selected?.Asset is { } a) _main!.ShowSideBySide(a.Record); }
    void Pose_Click(object sender, RoutedEventArgs e) => PoseChanged?.Invoke();
    void Preview_Click(object sender, RoutedEventArgs e) => LoadWanted?.Invoke("preview", false);
    void Full_Click(object sender, RoutedEventArgs e) => LoadWanted?.Invoke("full", false);
    void Spawn_Click(object sender, RoutedEventArgs e) => LoadWanted?.Invoke("full", true);
    void SpawnAnim_Click(object sender, RoutedEventArgs e) => LoadWanted?.Invoke("animated", true);
    void Reset_Click(object sender, RoutedEventArgs e) => _ = _state?.Viewer.ResetView();
}
