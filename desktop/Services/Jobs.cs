using System.Collections.ObjectModel;
using System.Text.Json.Nodes;
using Microsoft.UI.Xaml.Controls;

namespace Meshyard.Services;

public sealed class JobFailedException(string message) : Exception(message);

/// <summary>One running or finished background job, as shown in the activity panel.</summary>
public sealed class JobItem : Observable
{
    string _label = "", _detail = "", _state = "running";
    int _percent = -1;

    public string Label { get => _label; set { if (Set(ref _label, value)) Raise(nameof(Title)); } }
    public string Detail { get => _detail; set => Set(ref _detail, value); }

    /// <summary>How far it is, or -1 for a job that can't tell.</summary>
    public int Percent
    {
        get => _percent;
        set
        {
            if (!Set(ref _percent, value)) return;
            Raise(nameof(PercentValue));
            Raise(nameof(NoPercent));
            Raise(nameof(Title));
        }
    }
    public double PercentValue => Math.Max(0, Percent);
    public bool NoPercent => Percent < 0;

    /// <summary>The pointer is on it: it stays until it can be read.</summary>
    public bool Held { get; set; }

    public string State
    {
        get => _state;
        set
        {
            if (!Set(ref _state, value)) return;
            Raise(nameof(IsRunning));
            Raise(nameof(Severity));
            Raise(nameof(Title));
        }
    }

    public bool IsRunning => State == "running";
    public InfoBarSeverity Severity => State switch
    {
        "done" => InfoBarSeverity.Success,
        "error" => InfoBarSeverity.Error,
        _ => InfoBarSeverity.Informational,
    };
    /// <summary>An error notice rather than a job: its label is already the title.</summary>
    public bool IsNotice { get; init; }
    /// <summary>The file it is about, or "".</summary>
    public string Path { get; init; } = "";
    public Microsoft.UI.Xaml.Visibility HasPath => Path == "" ? Microsoft.UI.Xaml.Visibility.Collapsed : Microsoft.UI.Xaml.Visibility.Visible;
    public string Title => IsNotice ? Label : State switch { "done" => $"{Label}: done", "error" => $"{Label}: failed", _ => Percent < 0 ? Label : $"{Label}: {Percent}%" };
}

/// <summary>Polls the engine's background jobs and lists them for the activity panel.</summary>
public sealed class Jobs(Api api)
{
    public ObservableCollection<JobItem> Items { get; } = [];

    /// <summary>A message came, went or finished.</summary>
    public event Action? Changed;

    /// <summary>Show a message for a few seconds.</summary>
    public void Notice(string title, string message, bool error, string path = "")
    {
        var item = new JobItem { Label = title, Detail = message, State = error ? "error" : "done", IsNotice = true, Path = path };
        Items.Insert(0, item);
        Leave(item);
    }

    /// <summary>Take away every message but the jobs still running.</summary>
    public void Clear()
    {
        foreach (var item in Items.Where(i => !i.IsRunning).ToList()) Items.Remove(item);
        Changed?.Invoke();
    }

    public void Remove(JobItem item)
    {
        Items.Remove(item);
        Changed?.Invoke();
    }

    /// <summary>Wait for a job; reports each new log line and how far it is (0 to 100, when it can
    /// tell); returns its result or throws.
    /// A quiet job stays out of the activity panel.</summary>
    public async Task<JsonNode> RunAsync(string jobId, Action<string>? onLog = null, bool quiet = false,
                                         Action<int>? onPercent = null)
    {
        var item = new JobItem { Label = "Working…" };
        if (!quiet) Items.Insert(0, item);
        var seen = 0;
        while (true)
        {
            JsonNode j;
            try { j = await api.GetAsync($"api/jobs/{jobId}"); }
            catch (Exception e)
            {
                item.State = "error";
                item.Detail = e.Message;
                if (!quiet) Leave(item);
                throw new JobFailedException(e.Message);
            }
            item.Label = j.Str("label", item.Label);
            var log = (j["log"] as JsonArray)?.Select(x => x?.GetValue<string>() ?? "").ToList() ?? [];
            for (; seen < log.Count; seen++) onLog?.Invoke(log[seen]);
            item.Detail = string.Join("\n", log.TakeLast(3).Select(l => l.Trim()).Where(l => l.Length > 0));
            var state = j.Str("state", "running");
            if (j["percent"] != null)
            {
                item.Percent = (int)j.Long("percent");
                onPercent?.Invoke(item.Percent);
            }
            if (state == "done")
            {
                item.State = "done";
                item.Detail = "";
                if (!quiet) Leave(item);
                return j["result"] ?? new JsonObject();
            }
            if (state == "error")
            {
                var err = j.Str("error", "failed");
                item.State = "error";
                item.Detail = err;
                if (!quiet) Leave(item);
                throw new JobFailedException(err);
            }
            await Task.Delay(700);
        }
    }

    /// <summary>A finished message goes by itself: errors after 10 seconds, longer ones after up
    /// to 20, and not while the pointer is on them.</summary>
    async void Leave(JobItem item)
    {
        // the same message again takes the old one's place
        foreach (var old in Items.Where(i => i != item && !i.IsRunning && i.Title == item.Title && i.Detail == item.Detail).ToList())
            Items.Remove(old);
        Changed?.Invoke();
        await Task.Delay(item.State == "error" ? Math.Clamp(6000 + 50 * item.Detail.Length, 10_000, 20_000) : 5000);
        while (item.Held && Items.Contains(item)) await Task.Delay(1000);
        Remove(item);
    }
}
