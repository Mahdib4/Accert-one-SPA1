using System;
using UnityEngine;
using UnityEngine.InputSystem;

namespace ApexFormula.Circuits
{
    /// <summary>
    /// Play Mode circuit inspector & Mie trackside tour camera for SuzukaCircuit.
    /// Supports 10 viewpoints (1-9, 0), Lap Cam (L), Pit Lane Cam (P), Free-Fly (F / WASD+QE+RMB),
    /// speed +/- control, and toggleable HUD (H). Uses New Input System.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    public sealed class SuzukaCircuitCameraTour : MonoBehaviour
    {
        public enum TourMode
        {
            Viewpoint,
            LapCam,
            PitCam,
            FreeFly
        }

        [Header("Scene Viewpoints (assign in Editor setup)")]
        public Transform[] viewpoints = Array.Empty<Transform>();
        public string[] viewpointNames = new[]
        {
            "1. Start/Finish & Pit Complex",
            "2. Figure-8 Crossover",
            "3. Ferris Wheel & Chicane",
            "4. S-Curves & Dunlop",
            "5. Turn 1-2 First Curve",
            "6. Degner 1-2 & Underpass",
            "7. Hairpin Turn 11",
            "8. Spoon Curve",
            "9. 130R Approach",
            "10. Suzuka Aerial Overview"
        };

        [Header("Speeds (m/s)")]
        public float lapSpeed = 58f;
        public float pitSpeed = 20f;
        public float flySpeed = 65f;
        public float lookSensitivity = 0.20f;

        private const string RouteResource = "ApexFormula/Circuits/Routes/SuzukaCircuit";
        private const string PitResource = "ApexFormula/Circuits/Pits/SuzukaCircuit";

        private TourMode _mode = TourMode.Viewpoint;
        private int _activeViewpointIndex;
        private bool _paused;
        private bool _showHud = true;

        private float _lapDist;
        private float _pitDist;
        private float _yaw;
        private float _pitch;

        private Vector3[] _lapPoints = Array.Empty<Vector3>();
        private float[] _lapCumDist = Array.Empty<float>();
        private float _lapTotalDist;

        private Vector3[] _pitPoints = Array.Empty<Vector3>();
        private float[] _pitCumDist = Array.Empty<float>();
        private float _pitTotalDist;

        private Vector3[] _turnApexes = Array.Empty<Vector3>();

        private GUIStyle _panelStyle;
        private GUIStyle _buttonStyle;
        private GUIStyle _activeButtonStyle;
        private GUIStyle _labelStyle;
        private Texture2D _panelBg;

        [Serializable]
        private sealed class Vec3Dto
        {
            public float x;
            public float y;
            public float z;
            public Vector3 ToVector3() => new Vector3(x, y, z);
        }

        [Serializable]
        private sealed class RouteFile
        {
            public Vec3Dto[] routePoints;
            public Vec3Dto[] turnApexes;
        }

        [Serializable]
        private sealed class PitFile
        {
            public Vec3Dto[] path;
        }

        private void Awake()
        {
            LoadTrackPaths();
            SyncEulerFromTransform();
            if (viewpoints != null && viewpoints.Length > 0 && viewpoints[0] != null)
            {
                JumpToViewpoint(0);
            }
        }

        private void OnDestroy()
        {
            if (_panelBg != null)
            {
                Destroy(_panelBg);
                _panelBg = null;
            }
        }

        private void LoadTrackPaths()
        {
            var routeAsset = Resources.Load<TextAsset>(RouteResource);
            if (routeAsset != null)
            {
                var route = JsonUtility.FromJson<RouteFile>(routeAsset.text);
                if (route != null)
                {
                    if (route.routePoints != null && route.routePoints.Length >= 2)
                    {
                        _lapPoints = ToVectorArray(route.routePoints);
                        BuildCumulativeDistances(_lapPoints, true, out _lapCumDist, out _lapTotalDist);
                    }
                    if (route.turnApexes != null && route.turnApexes.Length > 0)
                    {
                        _turnApexes = ToVectorArray(route.turnApexes);
                    }
                }
            }

            var pitAsset = Resources.Load<TextAsset>(PitResource);
            if (pitAsset != null)
            {
                var pit = JsonUtility.FromJson<PitFile>(pitAsset.text);
                if (pit != null && pit.path != null && pit.path.Length >= 2)
                {
                    _pitPoints = ToVectorArray(pit.path);
                    BuildCumulativeDistances(_pitPoints, false, out _pitCumDist, out _pitTotalDist);
                }
            }
        }

        private static Vector3[] ToVectorArray(Vec3Dto[] src)
        {
            var arr = new Vector3[src.Length];
            for (int i = 0; i < src.Length; i++) arr[i] = src[i].ToVector3();
            return arr;
        }

        private static void BuildCumulativeDistances(Vector3[] pts, bool closedLoop, out float[] cumDist, out float totalDist)
        {
            int count = closedLoop ? pts.Length + 1 : pts.Length;
            cumDist = new float[count];
            cumDist[0] = 0f;
            float acc = 0f;
            for (int i = 1; i < count; i++)
            {
                acc += Vector3.Distance(pts[i - 1], pts[i % pts.Length]);
                cumDist[i] = acc;
            }
            totalDist = acc;
        }

        private void Update()
        {
            HandleKeyboardShortcuts();
            switch (_mode)
            {
                case TourMode.LapCam: UpdateLapCam(); break;
                case TourMode.PitCam: UpdatePitCam(); break;
                case TourMode.Viewpoint: CheckFlyInputActivation(); break;
                case TourMode.FreeFly: UpdateFreeFly(); break;
            }
        }

        private void HandleKeyboardShortcuts()
        {
            var kb = Keyboard.current;
            if (kb == null) return;

            if (kb.hKey.wasPressedThisFrame) _showHud = !_showHud;
            if (kb.spaceKey.wasPressedThisFrame) _paused = !_paused;
            if (kb.lKey.wasPressedThisFrame) SetMode(TourMode.LapCam);
            if (kb.pKey.wasPressedThisFrame) SetMode(TourMode.PitCam);
            if (kb.fKey.wasPressedThisFrame) SetMode(TourMode.FreeFly);
            if (kb.equalsKey.wasPressedThisFrame || kb.numpadPlusKey.wasPressedThisFrame) AdjustSpeed(1.25f);
            if (kb.minusKey.wasPressedThisFrame || kb.numpadMinusKey.wasPressedThisFrame) AdjustSpeed(0.8f);

            if (kb.digit1Key.wasPressedThisFrame) JumpToViewpoint(0);
            if (kb.digit2Key.wasPressedThisFrame) JumpToViewpoint(1);
            if (kb.digit3Key.wasPressedThisFrame) JumpToViewpoint(2);
            if (kb.digit4Key.wasPressedThisFrame) JumpToViewpoint(3);
            if (kb.digit5Key.wasPressedThisFrame) JumpToViewpoint(4);
            if (kb.digit6Key.wasPressedThisFrame) JumpToViewpoint(5);
            if (kb.digit7Key.wasPressedThisFrame) JumpToViewpoint(6);
            if (kb.digit8Key.wasPressedThisFrame) JumpToViewpoint(7);
            if (kb.digit9Key.wasPressedThisFrame) JumpToViewpoint(8);
            if (kb.digit0Key.wasPressedThisFrame) JumpToViewpoint(9);

            if ((_mode == TourMode.LapCam || _mode == TourMode.PitCam) && _paused) CheckFlyInputActivation();
        }

        private void CheckFlyInputActivation()
        {
            var kb = Keyboard.current;
            var mouse = Mouse.current;
            bool moveHeld = kb != null && (kb.wKey.isPressed || kb.aKey.isPressed || kb.sKey.isPressed || kb.dKey.isPressed || kb.qKey.isPressed || kb.eKey.isPressed);
            bool lookHeld = mouse != null && mouse.rightButton.isPressed;
            if (moveHeld || lookHeld) SetMode(TourMode.FreeFly);
        }

        private void AdjustSpeed(float factor)
        {
            if (_mode == TourMode.PitCam) pitSpeed = Mathf.Clamp(pitSpeed * factor, 4f, 120f);
            else if (_mode == TourMode.FreeFly) flySpeed = Mathf.Clamp(flySpeed * factor, 5f, 350f);
            else lapSpeed = Mathf.Clamp(lapSpeed * factor, 8f, 180f);
        }

        private void SetMode(TourMode mode)
        {
            if (mode == TourMode.LapCam && _lapPoints.Length < 2) return;
            if (mode == TourMode.PitCam && _pitPoints.Length < 2) return;
            _mode = mode;
            if (mode == TourMode.FreeFly) SyncEulerFromTransform();
            else if (mode == TourMode.LapCam) ApplyPathCamera(_lapPoints, _lapCumDist, _lapTotalDist, true, _lapDist, 28f, 3.2f);
            else if (mode == TourMode.PitCam) ApplyPathCamera(_pitPoints, _pitCumDist, _pitTotalDist, false, _pitDist, 18f, 2.2f);
        }

        private void JumpToViewpoint(int index)
        {
            if (viewpoints == null || index < 0 || index >= viewpoints.Length || viewpoints[index] == null) return;
            _activeViewpointIndex = index;
            _mode = TourMode.Viewpoint;
            transform.SetPositionAndRotation(viewpoints[index].position, viewpoints[index].rotation);
            SyncEulerFromTransform();
        }

        private void SyncEulerFromTransform()
        {
            Vector3 euler = transform.eulerAngles;
            _yaw = euler.y;
            _pitch = euler.x > 180f ? euler.x - 360f : euler.x;
            _pitch = Mathf.Clamp(_pitch, -85f, 85f);
        }

        private void UpdateLapCam()
        {
            if (_lapPoints.Length < 2 || _lapTotalDist <= 0.01f) return;
            if (!_paused) _lapDist = (_lapDist + lapSpeed * Time.deltaTime) % _lapTotalDist;
            ApplyPathCamera(_lapPoints, _lapCumDist, _lapTotalDist, true, _lapDist, 28f, 3.2f);
        }

        private void UpdatePitCam()
        {
            if (_pitPoints.Length < 2 || _pitTotalDist <= 0.01f) return;
            if (!_paused) _pitDist = (_pitDist + pitSpeed * Time.deltaTime) % _pitTotalDist;
            ApplyPathCamera(_pitPoints, _pitCumDist, _pitTotalDist, false, _pitDist, 18f, 2.2f);
        }

        private void ApplyPathCamera(Vector3[] pts, float[] cumDist, float totalDist, bool closedLoop, float dist, float lookAheadMeters, float eyeHeight)
        {
            Vector3 pos = SampleAlongPath(pts, cumDist, totalDist, closedLoop, dist);
            float aheadDist = closedLoop ? (dist + lookAheadMeters) % totalDist : Mathf.Min(dist + lookAheadMeters, totalDist);
            Vector3 target = SampleAlongPath(pts, cumDist, totalDist, closedLoop, aheadDist);
            transform.position = pos + Vector3.up * eyeHeight;
            Vector3 dir = (target + Vector3.up * (eyeHeight * 0.45f)) - transform.position;
            if (dir.sqrMagnitude > 0.001f)
            {
                Quaternion desired = Quaternion.LookRotation(dir.normalized, Vector3.up);
                transform.rotation = Quaternion.Slerp(transform.rotation, desired, Mathf.Clamp01(Time.deltaTime * 10f));
            }
        }

        private static Vector3 SampleAlongPath(Vector3[] pts, float[] cumDist, float totalDist, bool closedLoop, float dist)
        {
            if (pts.Length == 0) return Vector3.zero;
            if (pts.Length == 1 || totalDist <= 0.001f) return pts[0];
            float clamped = closedLoop ? Mathf.Repeat(dist, totalDist) : Mathf.Clamp(dist, 0f, totalDist);
            int lo = 0, hi = cumDist.Length - 2;
            while (lo < hi)
            {
                int mid = (lo + hi) >> 1;
                if (cumDist[mid + 1] < clamped) lo = mid + 1;
                else hi = mid;
            }
            float segStart = cumDist[lo], segEnd = cumDist[lo + 1];
            float t = segEnd > segStart ? (clamped - segStart) / (segEnd - segStart) : 0f;
            return Vector3.Lerp(pts[lo], pts[(lo + 1) % pts.Length], t);
        }

        private void UpdateFreeFly()
        {
            var mouse = Mouse.current;
            if (mouse != null && mouse.rightButton.isPressed)
            {
                Vector2 delta = mouse.delta.ReadValue();
                _yaw += delta.x * lookSensitivity;
                _pitch = Mathf.Clamp(_pitch - delta.y * lookSensitivity, -85f, 85f);
                transform.rotation = Quaternion.Euler(_pitch, _yaw, 0f);
            }
            var kb = Keyboard.current;
            if (kb == null) return;
            Vector3 move = Vector3.zero;
            if (kb.wKey.isPressed) move += transform.forward;
            if (kb.sKey.isPressed) move -= transform.forward;
            if (kb.dKey.isPressed) move += transform.right;
            if (kb.aKey.isPressed) move -= transform.right;
            if (kb.eKey.isPressed) move += Vector3.up;
            if (kb.qKey.isPressed) move -= Vector3.up;
            if (move.sqrMagnitude > 0.001f)
            {
                float boost = kb.leftShiftKey.isPressed ? 2.8f : 1f;
                transform.position += move.normalized * (flySpeed * boost * Time.deltaTime);
            }
        }

        private string GetNearestCornerLabel()
        {
            if (_turnApexes.Length == 0) return "--";
            int bestIdx = 0;
            float bestSq = float.MaxValue;
            Vector3 p = transform.position;
            for (int i = 0; i < _turnApexes.Length; i++)
            {
                float sq = (_turnApexes[i] - p).sqrMagnitude;
                if (sq < bestSq) { bestSq = sq; bestIdx = i; }
            }
            return $"T{bestIdx + 1} ({Mathf.Sqrt(bestSq):0}m)";
        }

        private void EnsureStyles()
        {
            if (_panelBg == null)
            {
                _panelBg = new Texture2D(1, 1);
                _panelBg.SetPixel(0, 0, new Color(0.06f, 0.08f, 0.12f, 0.84f));
                _panelBg.Apply();
            }
            if (_panelStyle == null)
            {
                _panelStyle = new GUIStyle(GUI.skin.box) { padding = new RectOffset(10, 10, 8, 8) };
                _panelStyle.normal.background = _panelBg;
            }
            if (_buttonStyle == null) _buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = 12 };
            if (_activeButtonStyle == null)
            {
                _activeButtonStyle = new GUIStyle(GUI.skin.button) { fontSize = 12, fontStyle = FontStyle.Bold };
                _activeButtonStyle.normal.textColor = new Color(0.95f, 0.78f, 0.22f);
            }
            if (_labelStyle == null)
            {
                _labelStyle = new GUIStyle(GUI.skin.label) { fontSize = 12, richText = false };
                _labelStyle.normal.textColor = Color.white;
            }
        }

        private void OnGUI()
        {
            EnsureStyles();
            if (!_showHud)
            {
                if (GUI.Button(new Rect(12f, 12f, 110f, 26f), "Show HUD (H)", _buttonStyle)) _showHud = true;
                return;
            }
            GUILayout.BeginArea(new Rect(12f, 12f, 560f, 148f), _panelStyle);
            float activeSpeed = _mode == TourMode.PitCam ? pitSpeed : (_mode == TourMode.FreeFly ? flySpeed : lapSpeed);
            float activeDist = _mode == TourMode.PitCam ? _pitDist : _lapDist;
            string vpLabel = _mode == TourMode.Viewpoint && viewpoints != null && _activeViewpointIndex < viewpoints.Length
                ? (viewpointNames != null && _activeViewpointIndex < viewpointNames.Length ? viewpointNames[_activeViewpointIndex] : $"View {_activeViewpointIndex + 1}")
                : _mode.ToString();

            GUILayout.Label(
                $"Suzuka Circuit (Japan GP) | Mode: {vpLabel} | Speed: {activeSpeed * 3.6f:0} km/h ({activeSpeed:0} m/s) | Dist: {activeDist:0}m | Corner: {GetNearestCornerLabel()}",
                _labelStyle);

            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Lap Cam (L)", _mode == TourMode.LapCam ? _activeButtonStyle : _buttonStyle)) SetMode(TourMode.LapCam);
            if (GUILayout.Button("Pit Lane (P)", _mode == TourMode.PitCam ? _activeButtonStyle : _buttonStyle)) SetMode(TourMode.PitCam);
            if (GUILayout.Button("Free Fly (F)", _mode == TourMode.FreeFly ? _activeButtonStyle : _buttonStyle)) SetMode(TourMode.FreeFly);
            if (GUILayout.Button(_paused ? "Play (Space)" : "Pause (Space)", _buttonStyle)) _paused = !_paused;
            if (GUILayout.Button("-", _buttonStyle, GUILayout.Width(28f))) AdjustSpeed(0.8f);
            if (GUILayout.Button("+", _buttonStyle, GUILayout.Width(28f))) AdjustSpeed(1.25f);
            if (GUILayout.Button("Hide (H)", _buttonStyle)) _showHud = false;
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            int vpCount = Mathf.Min(10, viewpoints != null ? viewpoints.Length : 0);
            for (int i = 0; i < vpCount; i++)
            {
                bool isActive = _mode == TourMode.Viewpoint && _activeViewpointIndex == i;
                string btnLbl = i == 9 ? "0" : $"{i + 1}";
                if (GUILayout.Button(btnLbl, isActive ? _activeButtonStyle : _buttonStyle)) JumpToViewpoint(i);
            }
            GUILayout.EndHorizontal();

            GUILayout.Label(
                "Keys: [1-9,0] Viewpoints | [L] Lap | [P] Pit Lane | [F] Free-Fly (WASD+QE+RMB+Shift) | [+/-] Speed | [H] HUD",
                _labelStyle);
            GUILayout.EndArea();
        }
    }
}
