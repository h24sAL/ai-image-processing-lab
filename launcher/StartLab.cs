// Console launcher for AI Image Processing Lab.
// Builds to Start-Lab.exe next to start-lab.ps1.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;

namespace AiImageProcessingLab
{
    internal static class Program
    {
        private static int Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            Console.Title = "AI Image Processing Lab";

            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(
                Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            string script = Path.Combine(exeDir, "start-lab.ps1");

            if (!File.Exists(script))
            {
                Console.Error.WriteLine("start-lab.ps1 not found:");
                Console.Error.WriteLine("  " + script);
                Console.Error.WriteLine("Place Start-Lab.exe in the lab root folder.");
                PauseOnError();
                return 1;
            }

            string psArgs = BuildPowerShellArgs(script, args);
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = psArgs,
                WorkingDirectory = exeDir,
                UseShellExecute = false,
            };

            Console.WriteLine("Starting AI Image Processing Lab...");
            Console.WriteLine("Stop: Ctrl+C");
            Console.WriteLine();

            try
            {
                using (var proc = Process.Start(psi))
                {
                    if (proc == null)
                    {
                        Console.Error.WriteLine("Failed to start PowerShell.");
                        PauseOnError();
                        return 1;
                    }
                    proc.WaitForExit();
                    return proc.ExitCode;
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("Launch error: " + ex.Message);
                PauseOnError();
                return 1;
            }
        }

        private static string BuildPowerShellArgs(string script, string[] args)
        {
            var sb = new StringBuilder();
            sb.Append("-NoProfile -ExecutionPolicy Bypass -File ");
            sb.Append('"').Append(script).Append('"');
            foreach (string arg in args)
            {
                sb.Append(' ');
                if (arg.IndexOfAny(new[] { ' ', '\t', '"' }) >= 0)
                {
                    sb.Append('"').Append(arg.Replace("\"", "\\\"")).Append('"');
                }
                else
                {
                    sb.Append(arg);
                }
            }
            return sb.ToString();
        }

        private static void PauseOnError()
        {
            Console.WriteLine();
            Console.WriteLine("Press any key to close...");
            try { Console.ReadKey(true); } catch { /* non-interactive */ }
        }
    }
}
