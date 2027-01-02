using System.Collections.ObjectModel;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Text.Json.Nodes;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Data;
using Meshyard.Services;
using Windows.Foundation;

namespace Meshyard.Views;

public sealed partial class BrowsePanel : UserControl
{
    AppState? _state;
    MainWindow? _main;
    string _group = "ships";     // a group of the engine's, or favorites, recent, files, "" for everything
    string _query = "";
    string _lastMaker = "";
    bool _setting;
    bool _waitingForFacts;
    CancellationTokenSource? _typing;
    AssetSource? _source;

    public BrowsePanel()
    {
        InitializeComponent();
        _setting = true;
        Fill(SortBox, ("", "Maker and name"), ("name", "Name"), ("length", "Longest first"), ("speed", "Fastest first"), ("crew", "Largest crew first"));
        Fill(CrewBox, ("", "Any"), ("1-1", "1"), ("2-4", "2 to 4"), ("5-9", "5 to 9"), ("10-", "10 or more"));
        Fill(LengthBox, ("", "Any"), ("0-20", "Under 20 m"), ("20-40", "20 to 40 m"), ("40-80", "40 to 80 m"), ("80-", "80 m and longer"));
        Fill(MakerBox, ("", "Any"));
        Fill(RoleBox, ("", "Any"));
        _setting = false;
    }

    static void Fill(ComboBox box, params (string Id, string Label)[] items)
    {
        box.ItemsSource = items.Select(i => new Choice(i.Id, i.Label)).ToList();
        box.SelectedIndex = 0;
    }

    static string Picked(ComboBox box) => (box.SelectedItem as Choice)?.Id ?? "";

    public void Init(AppState state, MainWindow main)
    {
        _state = state;
        _main = main;
        state.ChannelChanged += Refresh;
        state.Viewer.Picture += (record, paint, url) =>
        {
            if (paint is "" or "default")
                foreach (var i in _source?.Where(i => i.Record == record) ?? []) i.SetPicture(state.Api.Url(url));
        };
        TilesButton.IsChecked = Prefs.Get("tiles") == "1";
        ShowTiles();
    }

    public void Refresh()
    {
        if (_state?.Channel == null) return;
        _lastMaker = "";
        _source = new AssetSource(this);
        Results.ItemsSource = Tiles.ItemsSource = null;
        Shown.ItemsSource = _source;
        NoResults.Visibility = Visibility.Collapsed;
    }

    ListViewBase Shown => TilesButton.IsChecked == true ? Tiles : Results;
    bool Everything => RawGeo.IsChecked == true;
    bool Filtered => new[] { SortBox, MakerBox, RoleBox, CrewBox, LengthBox }.Any(b => Picked(b) != "") || Everything;

    /// <summary>One page of the list (it asks for more as it scrolls).</summary>
    internal async Task<(List<AssetItem> Items, long Total)> FetchPage(int offset, AssetSource asking)
    {
        var s = _state!;
        try
        {
            if (_group == "files")
            {
                var f = await s.Api.GetAsync("api/assets", ("channel", s.Channel), ("q", _query), ("kind", "geometry"), ("offset", offset), ("limit", 100));
                if (asking != _source) return ([], 0);
                if (offset == 0) Say(f.Long("total"));
                return (f.Items("items").Select(n => AssetItem.From(n, s.Api)).ToList(), f.Long("total"));
            }
            var mine = _group is "favorites" or "recent";
            var sort = Picked(SortBox);
            var byMaker = sort == "" && _query == "" && !mine && _group is "ships" or "ground";
            var d = await s.Api.GetAsync("api/browse", ("channel", s.Channel), ("q", _query), ("group", mine ? "" : _group), ("list", mine ? _group : ""),
                ("maker", Picked(MakerBox)), ("role", Picked(RoleBox)), ("crew", Picked(CrewBox)), ("size", Picked(LengthBox)),
                ("sort", byMaker ? "maker" : sort), ("everything", Everything ? 1 : 0), ("offset", offset), ("limit", 100));
            if (asking != _source) return ([], 0);
            var total = d.Long("total");
            var items = d.Items("items").Select(n => AssetItem.From(n, s.Api)).ToList();
            foreach (var i in items)
            {
                i.UnderMaker = byMaker;
                if (byMaker && i.Maker != _lastMaker) i.Header = _lastMaker = i.Maker == "" ? "Others" : i.Maker;
                if (byMaker && i.Maker == "") _lastMaker = "";
            }
            if (byMaker)    // "Others" only once: unnamed makers all come last
                foreach (var i in items.Where(i => i.Maker == "").Skip(1)) i.Header = "";
            if (offset == 0)
            {
                Say(total);
                ShowGroups(d);
                ShowChoices(d);
                if (!d.Bool("facts_ready")) _ = WaitForFacts();
            }
            return (items, total);
        }
        catch (ApiException e)
        {
            CountText.Text = "";
            if (e.NeedsIndex) _ = s.LoadInstallsAsync();  // the workspace shows the indexing state
            else _main?.ShowError("Couldn't get the list", e.Message);
            return ([], 0);
        }
    }

    void Say(long total)
    {
        CountText.Text = $"{total:N0}";
        NoResults.Visibility = total == 0 ? Visibility.Visible : Visibility.Collapsed;
        NoTitle.Text = total == 0 && _query == "" && _group == "favorites" ? "No favorites yet"
            : _query == "" && _group == "recent" ? "Nothing viewed yet" : "Nothing matches";
        NoText.Text = _query == "" && _group == "favorites" ? "Open something and click the heart above it."
            : Filtered ? "Try clearing the filters." : "Try another word, or another group on the left.";
    }

    /// <summary>The ships' roles and sizes are worked out the first time a build is opened:
    /// show them as soon as they are there.</summary>
    async Task WaitForFacts()
    {
        if (_waitingForFacts) return;
        _waitingForFacts = true;
        try
        {
            for (var n = 0; n < 60; n++)
            {
                await Task.Delay(5000);
                var d = await _state!.Api.GetAsync("api/browse", ("channel", _state.Channel), ("group", _group is "favorites" or "recent" or "files" ? "" : _group), ("limit", 1));
                if (!d.Bool("facts_ready")) continue;
                ShowChoices(d);
                // filled in where they are: a fresh list would jump back to its top
                var all = new Dictionary<string, string>();
                foreach (var group in new[] { "ships", "ground" })
                {
                    var ships = await _state.Api.GetAsync("api/browse", ("channel", _state.Channel), ("group", group), ("everything", 1), ("limit", 5000));
                    foreach (var i in ships.Items("items")) all[i.Str("record")] = i.Str("role");
                }
                foreach (var i in _source ?? Enumerable.Empty<AssetItem>())
                    if (all.TryGetValue(i.Record, out var role)) i.Role = role;
                return;
            }
        }
        catch { }
        finally { _waitingForFacts = false; }
    }

    static readonly Dictionary<string, string> Glyphs = new()
    {
        ["favorites"] = "\uEB51", ["recent"] = "\uE81C", [""] = "\uE8A9", ["ships"] = "\uE709", ["ground"] = "\uE804", ["ship_weapons"] = "\uE7C1",
        ["ship_parts"] = "\uE950", ["hand_weapons"] = "\uE81E", ["armor"] = "\uEA18", ["clothing"] = "\uE77B", ["creatures"] = "\uE716",
        ["props"] = "\uE7B8", ["other"] = "\uE712", ["files"] = "\uE8B7",
    };
    internal static string GlyphOf(string group) => Glyphs.GetValueOrDefault(group, "\uE7B8");

    void ShowGroups(JsonNode d)
    {
        // while searching, the numbers say where the matches are
        var found = _query != "" && d["counts"] is JsonObject c ? c : null;
        var rows = new List<ListGroup>
        {
            new("favorites", "Favorites", Glyphs["favorites"], d.Long("favorites")),
            new("recent", "Recently viewed", Glyphs["recent"], d.Long("recent")),
            new("", "Everything", Glyphs[""], found != null ? found.Sum(k => k.Value!.GetValue<long>()) : d.Items("groups").Sum(g => g.Long("n"))),
        };
        rows.AddRange(d.Items("groups").Select(g => new ListGroup(g.Str("id"), g.Str("title"), GlyphOf(g.Str("id")),
            found != null ? found.Long(g.Str("id")) : g.Long("n"))));
        if (Everything) rows.Add(new ListGroup("files", "Model files", Glyphs["files"], -1));
        _setting = true;
        if (Groups.ItemsSource is not List<ListGroup> old || !old.SequenceEqual(rows)) Groups.ItemsSource = rows;
        var mine = rows.FirstOrDefault(r => r.Id == _group) ?? rows[2];
        Groups.SelectedItem = mine;
        GroupTitle.Text = mine.Title;
        _setting = false;
    }

    void ShowChoices(JsonNode d)
    {
        _setting = true;
        foreach (var (box, key) in new[] { (MakerBox, "makers"), (RoleBox, "roles") })
        {
            var keep = Picked(box);
            var items = new List<Choice> { new("", "Any") };
            items.AddRange(d.Items(key).Select(x => x.GetValue<string>()).Select(x => new Choice(x, x)));
            if (keep != "" && items.All(i => i.Id != keep)) items.Add(new Choice(keep, keep));
            box.ItemsSource = items;
            box.SelectedItem = items.First(i => i.Id == keep);
        }
        foreach (var box in new[] { RoleBox, CrewBox, LengthBox })
            box.Visibility = d.Items("roles").Any() || Picked(box) != "" ? Visibility.Visible : Visibility.Collapsed;
        ResetFilters.IsEnabled = Filtered;
        FilterButton.Style = (Style)Application.Current.Resources[Filtered ? "AccentButtonStyle" : "DefaultButtonStyle"];
        _setting = false;
    }

    void Groups_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_setting || Groups.SelectedItem is not ListGroup g || g.Id == _group) return;
        _group = g.Id;
        GroupTitle.Text = g.Title;
        ClearChoices();
        Refresh();
    }

    void ClearChoices()
    {
        _setting = true;
        foreach (var box in new[] { SortBox, MakerBox, RoleBox, CrewBox, LengthBox }) box.SelectedIndex = 0;
        _setting = false;
    }

    void Filter_Changed(object sender, SelectionChangedEventArgs e) { if (!_setting && _state != null) Refresh(); }

    void Everything_Click(object sender, RoutedEventArgs e)
    {
        if (!Everything && _group == "files") _group = "ships";
        Refresh();
    }

    void ResetFilters_Click(object sender, RoutedEventArgs e)
    {
        ClearChoices();
        RawGeo.IsChecked = false;
        if (_group == "files") _group = "ships";
        Refresh();
    }

    void Tiles_Click(object sender, RoutedEventArgs e)
    {
        Prefs.Set("tiles", TilesButton.IsChecked == true ? "1" : "0");
        ShowTiles();
        Refresh();
    }

    void ShowTiles()
    {
        Tiles.Visibility = TilesButton.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        Results.Visibility = TilesButton.IsChecked == true ? Visibility.Collapsed : Visibility.Visible;
    }

    async void Search_TextChanged(AutoSuggestBox sender, AutoSuggestBoxTextChangedEventArgs args)
    {
        if (args.Reason != AutoSuggestionBoxTextChangeReason.UserInput) return;
        _typing?.Cancel();
        var cts = _typing = new CancellationTokenSource();
        try { await Task.Delay(220, cts.Token); } catch (TaskCanceledException) { return; }
        _query = sender.Text.Trim();
        Refresh();
    }

    void Search_QuerySubmitted(AutoSuggestBox sender, AutoSuggestBoxQuerySubmittedEventArgs args)
    {
        _typing?.Cancel();
        _query = sender.Text.Trim();
        Refresh();
    }

    /// <summary>Look through every group (the search box in the title bar).</summary>
    public void SearchEverything(string text)
    {
        _group = "";
        ClearChoices();
        Search.Text = text;
        _query = text.Trim();
        Refresh();
    }

    /// <summary>A heart was clicked: the number beside Favorites, and the list when it shows them.</summary>
    public async void FavoritesChanged()
    {
        if (_group == "favorites") { Refresh(); return; }
        try
        {
            var d = await _state!.Api.GetAsync("api/browse", ("channel", _state.Channel), ("q", _query), ("everything", Everything ? 1 : 0), ("limit", 1));
            ShowGroups(d);
        }
        catch { }
    }

    void Results_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if ((sender as ListViewBase)?.SelectedItem is AssetItem a) Open(a);
    }

    public void Open(AssetItem a)
    {
        _state!.Select(new Target { Asset = a, Name = a.Name, Meta = a.Line });
        if (a.Category != "geometry")
            _ = Viewed(a.Record);
    }

    async Task Viewed(string record)
    {
        try { await _state!.Api.PostAsync("api/library/viewed", new JsonObject { ["record"] = record }); }
        catch { }
    }

    /// <summary>Called when a figure is selected elsewhere, so the list doesn't look selected.</summary>
    public void ClearSelection() => Results.SelectedItem = Tiles.SelectedItem = null;
}

/// <summary>The list's entries, loaded a page at a time as it scrolls.</summary>
sealed class AssetSource(BrowsePanel owner) : ObservableCollection<AssetItem>, ISupportIncrementalLoading
{
    long _total = -1;
    bool _busy;

    public bool HasMoreItems => _total < 0 || Count < _total;

    public IAsyncOperation<LoadMoreItemsResult> LoadMoreItemsAsync(uint count) =>
        AsyncInfo.Run(async _ =>
        {
            if (_busy) return new LoadMoreItemsResult { Count = 0 };
            _busy = true;
            try
            {
                var (items, total) = await owner.FetchPage(Count, this);
                _total = items.Count == 0 ? Count : total;
                foreach (var i in items) Add(i);
                return new LoadMoreItemsResult { Count = (uint)items.Count };
            }
            finally { _busy = false; }
        });
}
