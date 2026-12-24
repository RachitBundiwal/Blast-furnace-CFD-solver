// Player builds from the menu (BF Twin/...) or the command line, e.g.
//   Unity.exe -batchmode -quit -projectPath twin/unity/BFTwinViewer -executeMethod BFTwin.EditorTools.Build.Player -logFile build.log
// Windows player (Mono) -> twin/unity/Build/Windows/BFTwinViewer.exe, WebGL -> twin/unity/Build/WebGL. Batch mode exits 0 or 1.
using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace BFTwin.EditorTools
{
    public static class Build
    {
        const string Scene = "Assets/Scenes/Main.unity";                 // empty: the runtime bootstrap builds everything

        [MenuItem("BF Twin/Build Windows Player")]
        public static void Player() => Run(BuildTarget.StandaloneWindows64, "Build/Windows/BFTwinViewer.exe");

        [MenuItem("BF Twin/Build WebGL")]
        public static void WebGL() => Run(BuildTarget.WebGL, "Build/WebGL");

        static void Run(BuildTarget target, string output)
        {
            bool ok = false;
            try
            {
                if (!File.Exists(Scene))
                {
                    if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
                    Directory.CreateDirectory(Path.GetDirectoryName(Scene));
                    EditorSceneManager.SaveScene(EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single), Scene, false);
                }
                EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(Scene, true) };
                PlayerSettings.productName = "BF Twin Viewer";
                PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
                PlayerSettings.defaultScreenWidth = PlayerSettings.defaultWebScreenWidth = 1600;   // the web canvas too: the HUD is laid out for 1600 x 900
                PlayerSettings.defaultScreenHeight = PlayerSettings.defaultWebScreenHeight = 900;
                PlayerSettings.SetStackTraceLogType(LogType.Log, StackTraceLogType.None);         // player.log without a stack per Debug.Log
                PlayerSettings.SplashScreen.show = false;                                         // its fade-out dims the first seconds
                PlayerSettings.resizableWindow = true;
                PlayerSettings.runInBackground = true;
                PlayerSettings.WebGL.compressionFormat = WebGLCompressionFormat.Disabled;  // any static file server works
                var path = Path.GetFullPath(Path.Combine("..", output));                   // the editor runs in the project folder
                var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
                {
                    scenes = new[] { Scene }, locationPathName = path, target = target,
                    targetGroup = BuildPipeline.GetBuildTargetGroup(target), options = BuildOptions.None
                });
                ok = report.summary.result == BuildResult.Succeeded;
                Debug.Log($"BF Twin build {target}: {report.summary.result}, {report.summary.totalErrors} error(s) -> {path}");
            }
            catch (Exception e) { Debug.LogException(e); }
            if (Application.isBatchMode) EditorApplication.Exit(ok ? 0 : 1);
        }
    }
}
