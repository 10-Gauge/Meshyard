using System.Text.Json.Nodes;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Meshyard.Services;

namespace Meshyard.Views;

/// <summary>Ships side by side, and what changed from one build of the game to another.</summary>
public sealed partial class ComparePage : UserControl
{
    const int MostShips = 5;
    AppState? _state;
    MainWindow? _main;
    readonly List<string> _ships = [];
    int _shipsSeq, _findSeq, _detailSeq;
    List<Choice> _builds = [];
    HashSet<string> _cached = [];
    List<BuildRow> _rows = [];
    (string Old, string New) _compared;

    public ComparePage() => InitializeComponent();

    public void Init(AppState state, MainWindow main)
    {
        _state = state;
        _main = main;
        state.ChannelChanged += () => _ = ShowShips();
    }

    public void Activate()
    {
        if (BuildsPart.Visibility == Visibility.Visible) _ = LoadBuilds();
        else _ = ShowShips();
    }

    static Style Look(string key) => (Style)Application.Current.Resources[key];

    void Which_SelectionChanged(SelectorBar sender, SelectorBarSelectionChangedEventArgs args)
    {
        if (ShipsPart == null || BuildsPart == null) return;   // still loading
        var ships = sender.SelectedItem == WhichShips;
        ShipsPart.Visibility = ships ? Visibility.Visible : Visibility.Collapsed;
        BuildsPart.Visibility = ships ? Visibility.Collapsed : Visibility.Visible;
        if (!ships && _state != null) _ = LoadBuilds();
    }

    // ---------- ships ----------

    public void Add(string record)
    {
        Which.SelectedItem = WhichShips;
        if (_ships.Contains(record)) return;
        if (_ships.Count >= MostShips) _ships.RemoveAt(0);
        _ships.Add(record);
    }

    async void AddShip_TextChanged(AutoSuggestBox sender, AutoSuggestBoxTextChangedEventArgs args)
    {
        if (args.Reason != AutoSuggestionBoxTextChangeReason.UserInput) return;
        var seq = ++_findSeq;
        await Task.Delay(180);
        if (seq != _findSeq) return;
        var found = await Find(sender.Text);
        if (seq == _findSeq) sender.ItemsSource = found;
    }

    async Task<List<AssetItem>> Find(string text)
    {
        if (text.Trim() == "") return [];
        try
        {
            var all = new List<AssetItem>();
            foreach (var group in new[] { "ships", "ground" })
            {
                var d = await _state!.Api.GetAsync("api/browse", ("channel", _state.Channel), ("q", text.Trim()), ("group", group), ("limit", 8));
                all.AddRange(d.Items("items").Select(i => AssetItem.From(i, _state.Api)));
            }
            return all;
        }
        catch { return []; }
    }

    async void AddShip_QuerySubmitted(AutoSuggestBox sender, AutoSuggestBoxQuerySubmittedEventArgs args)
    {
        _findSeq++;
        var pick = args.ChosenSuggestion as AssetItem ?? (await Find(sender.Text)).FirstOrDefault();
        if (pick == null) return;
        sender.Text = "";
        sender.ItemsSource = null;
        Add(pick.Record);
        await ShowShips();
    }

    async Task ShowShips()
    {
        var seq = ++_shipsSeq;
        NoShips.Visibility = _ships.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        if (_ships.Count == 0) { ClearTable(); return; }
        ShipsBusy.IsActive = true;
        try
        {
            var d = await _state!.Api.GetAsync("api/sidebyside", ("channel", _state.Channel), ("records", string.Join(",", _ships)));
            if (seq == _shipsSeq) FillTable(d.Items("items").ToList());
        }
        catch (Exception e) { if (seq == _shipsSeq) _main!.ShowError("Couldn't compare the ships", e.Message); }
        finally { if (seq == _shipsSeq) ShipsBusy.IsActive = false; }
    }

    void ClearTable()
    {
        Table.Children.Clear();
        Table.RowDefinitions.Clear();
        Table.ColumnDefinitions.Clear();
    }

    void Put(FrameworkElement e, int row, int column)
    {
        while (Table.RowDefinitions.Count <= row) Table.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(e, row);
        Grid.SetColumn(e, column);
        Table.Children.Add(e);
    }

    void FillTable(List<JsonNode> ships)
    {
        ClearTable();
        Table.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(130) });
        foreach (var _ in ships) Table.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(230) });
        var facts = new List<Dictionary<string, Fact>>();
        for (var i = 0; i < ships.Count; i++)
        {
            var ship = AssetItem.From(ships[i], _state!.Api);
            facts.Add(Facts.Lines(ships[i]["facts"]).ToDictionary(f => f.Section + "/" + f.Label));
            var head = new StackPanel { Spacing = 4, Margin = new Thickness(0, 0, 0, 8) };
            head.Children.Add(new Border
            {
                Height = 130, CornerRadius = new CornerRadius(6),
                Background = (Brush)Application.Current.Resources["ControlFillColorDefaultBrush"],
                Child = ship.Picture != null ? new Image { Source = ship.Picture, Stretch = Stretch.Uniform }
                    : new FontIcon { Glyph = ship.Glyph, FontSize = 28, Opacity = 0.4 },
            });
            var top = new Grid();
            top.Children.Add(new TextBlock { Text = ship.Title, Style = Look("BodyStrongTextBlockStyle"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 32, 0) });
            var close = new Button
            {
                Content = new FontIcon { Glyph = "\uE711", FontSize = 11 }, Padding = new Thickness(7),
                HorizontalAlignment = HorizontalAlignment.Right, VerticalAlignment = VerticalAlignment.Top, Style = Look("SubtleButtonStyle"),
            };
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(close, $"Take {ship.Title} out");
            close.Click += (_, _) => { _ships.RemoveAll(r => r.Equals(ship.Record, StringComparison.OrdinalIgnoreCase)); _ = ShowShips(); };
            top.Children.Add(close);
            head.Children.Add(top);
            head.Children.Add(new TextBlock { Text = ship.Maker, Style = Look("Secondary") });
            Put(head, 0, i + 1);
        }
        // every line any of them has, a section at a time
        var lines = facts.SelectMany(f => f.Values).DistinctBy(f => f.Section + "/" + f.Label).ToList();
        string[] order = ["About", "Flight", "Weapons", "Components"];
        var row = 1;
        foreach (var section in order)
        {
            var mine = lines.Where(l => l.Section == section).ToList();
            if (mine.Count == 0) continue;
            Put(new TextBlock { Text = section, Style = Look("SectionHeader") }, row++, 0);
            foreach (var line in mine)
            {
                Put(new TextBlock { Text = line.Label, Style = Look("Secondary"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 5, 0, 5) }, row, 0);
                var have = facts.Select(f => f.GetValueOrDefault(section + "/" + line.Label)).ToList();
                var most = have.Max(f => f?.Number ?? 0);
                for (var i = 0; i < have.Count; i++)
                {
                    var cell = new StackPanel { Spacing = 3, Margin = new Thickness(0, 5, 0, 5) };
                    var f = have[i];
                    var best = ships.Count > 1 && f is { Number: > 0 } && f.Number == most && have.Any(h => (h?.Number ?? 0) != most);
                    cell.Children.Add(new TextBlock
                    {
                        Text = f?.Value ?? "none", TextWrapping = TextWrapping.Wrap, Opacity = f == null ? 0.5 : 1,
                        FontWeight = best ? Microsoft.UI.Text.FontWeights.SemiBold : Microsoft.UI.Text.FontWeights.Normal,
                    });
                    if (ships.Count > 1 && f is { Number: > 0 } && most > 0)
                        cell.Children.Add(new ProgressBar { Maximum = most, Value = f.Number, HorizontalAlignment = HorizontalAlignment.Stretch });
                    Put(cell, row, i + 1);
                }
                row++;
            }
        }
    }

    // ---------- builds ----------

    async Task LoadBuilds()
    {
        try
        {
            var d = await _state!.Api.GetAsync("api/builds");
            var builds = d.Items("items").ToList();
            _cached = builds.Where(b => b.Bool("cached")).Select(b => b.Str("id")).ToHashSet();
            var now = builds.Select(b => new Choice(b.Str("id"), $"{b.Str("channel")} {b.Str("version")} ({b.Str("change")})")).ToList();
            if (now.SequenceEqual(_builds) && OldBox.ItemsSource != null) return;
            _builds = now;
            OldBox.ItemsSource = _builds;
            NewBox.ItemsSource = _builds;
            NewBox.SelectedIndex = _builds.Count > 0 ? 0 : -1;
            OldBox.SelectedIndex = _builds.Count > 1 ? 1 : -1;
            CompareButton.IsEnabled = _builds.Count > 1;
            BuildsNote.Text = _builds.Count > 1
                ? "Pick two builds and click Compare to see the ships and items that are new, gone or changed."
                : "Only one build of the game is on this PC so far. Meshyard remembers every build it reads, so after the next patch you can see here what changed.";
        }
        catch (Exception e) { _main!.ShowError("Couldn't list the builds", e.Message); }
    }

    async void Compare_Click(object sender, RoutedEventArgs e)
    {
        if (OldBox.SelectedItem is not Choice a || NewBox.SelectedItem is not Choice b) return;
        if (a.Id == b.Id) { _main!.ShowError("Pick two different builds", "From and To are the same build."); return; }
        CompareButton.IsEnabled = false;
        BuildsBusy.IsActive = true;
        try
        {
            var job = await _state!.Api.StartJobAsync("api/builds/compare", new JsonObject { ["a"] = a.Id, ["b"] = b.Id });
            var d = await _state.Jobs.RunAsync(job);
            _rows = new[] { "changed", "added", "removed" }.SelectMany(k => d.Items(k).Select(n => BuildRow.From(n, k, d["titles"]))).ToList();
            _compared = (a.Id, b.Id);
            KindChanged.Text = $"Changed {_rows.Count(r => r.Kind == "changed"):N0}";
            KindAdded.Text = $"New {_rows.Count(r => r.Kind == "added"):N0}";
            KindRemoved.Text = $"Gone {_rows.Count(r => r.Kind == "removed"):N0}";
            Kinds.Visibility = FindRow.Visibility = Visibility.Visible;
            ShowRows();
        }
        catch (JobFailedException) { }
        catch (Exception ex) { _main!.ShowError("Couldn't compare the builds", ex.Message); }
        finally
        {
            CompareButton.IsEnabled = true;
            BuildsBusy.IsActive = false;
        }
    }

    void Kinds_SelectionChanged(SelectorBar sender, SelectorBarSelectionChangedEventArgs args) { if (_state != null) ShowRows(); }
    void FindRow_TextChanged(AutoSuggestBox sender, AutoSuggestBoxTextChangedEventArgs args) => ShowRows();

    void ShowRows()
    {
        if (Kinds.Visibility != Visibility.Visible) return;
        var kind = Kinds.SelectedItem == KindAdded ? "added" : Kinds.SelectedItem == KindRemoved ? "removed" : "changed";
        var words = FindRow.Text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var rows = _rows.Where(r => r.Kind == kind && words.All(w => $"{r.Name} {r.Summary} {r.Record}".Contains(w, StringComparison.OrdinalIgnoreCase))).ToList();
        Detail.Children.Clear();
        Rows.ItemsSource = rows;
        BuildsNote.Text = rows.Count == 0 ? "Nothing here." : "";
    }

    void Rows_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        Detail.Children.Clear();
        if (Rows.SelectedItem is not BuildRow r) return;
        var seq = ++_detailSeq;
        Detail.Children.Add(new TextBlock { Text = r.Name, Style = Look("SubtitleTextBlockStyle"), TextWrapping = TextWrapping.Wrap });
        Detail.Children.Add(new TextBlock { Text = $"{r.Group} · {r.Record}", Style = Look("Secondary"), IsTextSelectionEnabled = true });
        foreach (var c in r.Changes) Detail.Children.Add(Change(c.Label, c.Old, c.New));
        if (r.Kind != "changed") return;
        if (_cached.Contains(_compared.Old) && _cached.Contains(_compared.New)) _ = ShowDetails(r, seq);
        else Detail.Children.Add(new TextBlock
        {
            Text = "Every single value can be listed only while both builds are still in Meshyard's folder.",
            Style = Look("Secondary"), TextWrapping = TextWrapping.Wrap,
        });
    }

    async Task ShowDetails(BuildRow r, int seq)
    {
        try
        {
            var d = await _state!.Api.GetAsync("api/builds/details", ("a", _compared.Old), ("b", _compared.New), ("record", r.Record));
            if (seq != _detailSeq) return;
            var all = d.Items("items").ToList();
            if (all.Count == 0) return;
            Detail.Children.Add(new TextBlock { Text = "In the game's own data", Style = Look("SectionHeader") });
            foreach (var c in all) Detail.Children.Add(Change(c.Str("where"), c.Str("old"), c.Str("new")));
        }
        catch { /* the summary above still stands */ }
    }

    static UIElement Change(string label, string old, string now)
    {
        var box = new StackPanel { Margin = new Thickness(0, 4, 0, 4) };
        box.Children.Add(new TextBlock { Text = label, Style = Look("Secondary"), TextWrapping = TextWrapping.Wrap });
        box.Children.Add(new TextBlock
        {
            Text = $"{(old == "" ? "nothing" : old)}  →  {(now == "" ? "nothing" : now)}",
            TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true,
        });
        return box;
    }
}
