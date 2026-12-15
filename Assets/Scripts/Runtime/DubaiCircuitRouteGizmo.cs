using System;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace ApexFormula.DubaiCircuit
{
    public class DubaiCircuitRouteGizmo : MonoBehaviour
    {
        [Header("Resources Paths (without .json)")]
        public string routeResourcePath = "ApexFormula/Circuits/Routes/DubaiCircuit";
        public string pitResourcePath = "ApexFormula/Circuits/Pits/DubaiCircuit";
        public bool showRoute = true;
        public bool showGrid = true;
        public bool showTurns = true;
        public bool showPit = true;

        [Serializable] public struct Vec3 { public float x, y, z; public Vector3 ToV3() => new Vector3(x, y, z); }
        [Serializable] public class PitBox { public float lane, x, y, z, yaw; }
        [Serializable]
        public class RouteData
        {
            public Vec3[] routePoints;
            public Vec3 gridPosition;
            public Vec3 gridForward;
            public float gridSlotSpacing = 8f;
            public float gridHalfWidth = 2.3f;
            public Vec3[] turnApexes;
        }
        [Serializable]
        public class PitData
        {
            public Vec3[] path;
            public int entryLineIndex;
            public int exitLineIndex;
            public PitBox[] boxes;
        }

        private RouteData _route;
        private PitData _pit;

        private void EnsureLoaded()
        {
            if (_route == null)
            {
                var ta = Resources.Load<TextAsset>(routeResourcePath);
                if (ta != null) _route = JsonUtility.FromJson<RouteData>(ta.text);
            }
            if (_pit == null)
            {
                var tp = Resources.Load<TextAsset>(pitResourcePath);
                if (tp != null) _pit = JsonUtility.FromJson<PitData>(tp.text);
            }
        }

        private void OnDrawGizmos()
        {
            EnsureLoaded();
            if (_route != null && _route.routePoints != null && _route.routePoints.Length > 2)
            {
                if (showRoute)
                {
                    Gizmos.color = Color.green;
                    var pts = _route.routePoints;
                    for (int i = 0; i < pts.Length; i++)
                    {
                        Vector3 a = pts[i].ToV3() + Vector3.up * 0.25f;
                        Vector3 b = pts[(i + 1) % pts.Length].ToV3() + Vector3.up * 0.25f;
                        Gizmos.DrawLine(a, b);
                    }
                }
                if (showGrid)
                {
                    Gizmos.color = Color.cyan;
                    Vector3 fwd = _route.gridForward.ToV3().normalized;
                    if (fwd.sqrMagnitude < 0.1f) fwd = Vector3.forward;
                    Vector3 right = new Vector3(fwd.z, 0f, -fwd.x);
                    Vector3 p0 = _route.gridPosition.ToV3();
                    for (int slot = 0; slot < 20; slot++)
                    {
                        float side = (slot % 2 == 0) ? -_route.gridHalfWidth : _route.gridHalfWidth;
                        Vector3 c = p0 - fwd * (slot * _route.gridSlotSpacing) + right * side + Vector3.up * 0.15f;
                        Vector3 fl = c + fwd * 2.0f - right * 0.95f;
                        Vector3 fr = c + fwd * 2.0f + right * 0.95f;
                        Vector3 rr = c - fwd * 2.0f + right * 0.95f;
                        Vector3 rl = c - fwd * 2.0f - right * 0.95f;
                        Gizmos.DrawLine(fl, fr); Gizmos.DrawLine(fr, rr);
                        Gizmos.DrawLine(rr, rl); Gizmos.DrawLine(rl, fl);
                    }
                }
                if (showTurns && _route.turnApexes != null)
                {
                    Gizmos.color = Color.yellow;
                    for (int k = 0; k < _route.turnApexes.Length; k++)
                    {
                        Vector3 p = _route.turnApexes[k].ToV3() + Vector3.up * 1.2f;
                        Gizmos.DrawSphere(p, 1.5f);
#if UNITY_EDITOR
                        Handles.Label(p + Vector3.up * 2.2f, $"T{k + 1}");
#endif
                    }
                }
            }
            if (showPit && _pit != null && _pit.path != null && _pit.path.Length > 1)
            {
                for (int i = 0; i < _pit.path.Length - 1; i++)
                {
                    bool inZone = i >= _pit.entryLineIndex && i <= _pit.exitLineIndex;
                    bool isTunnel = _pit.path[i].y < 0.0f;
                    Gizmos.color = isTunnel ? new Color(0.2f, 0.7f, 1f) : (inZone ? new Color(1f, 0.55f, 0.1f) : Color.white);
                    Gizmos.DrawLine(_pit.path[i].ToV3() + Vector3.up * 0.25f, _pit.path[i + 1].ToV3() + Vector3.up * 0.25f);
                }
                if (_pit.boxes != null)
                {
                    Gizmos.color = Color.magenta;
                    foreach (var b in _pit.boxes)
                    {
                        Quaternion rot = Quaternion.Euler(0f, b.yaw, 0f);
                        Vector3 c = new Vector3(b.x, b.y + 0.25f, b.z);
                        Gizmos.matrix = Matrix4x4.TRS(c, rot, Vector3.one);
                        Gizmos.DrawWireCube(Vector3.zero, new Vector3(2.1f, 0.3f, 4.4f));
                    }
                    Gizmos.matrix = Matrix4x4.identity;
                }
            }
        }
    }
}
