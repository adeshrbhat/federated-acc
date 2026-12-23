using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

class Dashboard {
    static bool Ready(string url) {
        try {
            var req = WebRequest.Create(url + "_stcore/health");
            req.Proxy = null;
            req.Timeout = 500;
            using (var response = req.GetResponse())
            using (var reader = new StreamReader(response.GetResponseStream()))
                return reader.ReadToEnd().Trim() == "ok";
        } catch (WebException) { return false; }
    }

    [STAThread]
    static int Main(string[] args) {
        bool test = args.Length == 1 && args[0] == "--self-test";
        bool first;
        using (var open = new EventWaitHandle(false, EventResetMode.AutoReset,
            test ? null : @"Local\AdeshAccDashboardOpen", out first)) {
            if (!first) { open.Set(); return 0; }
            var root = AppDomain.CurrentDomain.BaseDirectory;
            var python = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                @"major-project-venv\Scripts\python.exe");
            Process server = null;
            try {
                if (!File.Exists(python)) throw new FileNotFoundException("Missing Python environment at " + python);
                if (!File.Exists(Path.Combine(root, @"dashboard\app.py")))
                    throw new FileNotFoundException("Keep this launcher in the major project folder beside the dashboard folder.");
                var socket = new TcpListener(IPAddress.Loopback, 0);
                socket.Start();
                int port = ((IPEndPoint)socket.LocalEndpoint).Port;
                socket.Stop();
                string url = "http://127.0.0.1:" + port + "/";
                var start = new ProcessStartInfo(python,
                    @"-m streamlit run dashboard\app.py --server.headless=true --server.address=127.0.0.1 --server.port=" + port +
                    " --browser.gatherUsageStats=false") {
                    WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true
                };
                server = Process.Start(start);
                var elapsed = Stopwatch.StartNew();
                while (!Ready(url)) {
                    if (server.HasExited || elapsed.Elapsed.TotalSeconds > 60)
                        throw new Exception("Streamlit failed to start. Check the project Python environment.");
                    Thread.Sleep(250);
                }
                if (test) return 0;
                using (var tray = new NotifyIcon())
                using (var timer = new System.Windows.Forms.Timer()) {
                    tray.Icon = System.Drawing.SystemIcons.Application;
                    tray.Text = "ACC Dashboard";
                    tray.ContextMenuStrip = new ContextMenuStrip();
                    tray.ContextMenuStrip.Items.Add("Open dashboard", null, delegate { open.Set(); });
                    tray.ContextMenuStrip.Items.Add("Stop dashboard", null, delegate { Application.Exit(); });
                    tray.DoubleClick += delegate { open.Set(); };
                    tray.Visible = true;
                    timer.Interval = 300;
                    timer.Tick += delegate {
                        if (server.HasExited) { Application.Exit(); return; }
                        if (open.WaitOne(0)) {
                            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
                            catch { MessageBox.Show("Open this address in your browser\n" + url); }
                        }
                    };
                    open.Set();
                    timer.Start();
                    Application.Run();
                }
                return 0;
            } catch (Exception e) {
                if (!test) MessageBox.Show(e.Message, "ACC Dashboard");
                return 1;
            } finally {
                if (server != null) {
                    if (!server.HasExited) { server.Kill(); server.WaitForExit(); }
                    server.Dispose();
                }
            }
        }
    }
}
