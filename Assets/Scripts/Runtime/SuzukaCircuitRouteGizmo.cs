using UnityEngine;

namespace ApexFormula.Circuits
{
    /// <summary>
    /// Draws the SuzukaCircuit racing centerline and F1 pit lane gizmos in Scene View.
    /// </summary>
    public sealed class SuzukaCircuitRouteGizmo : MonoBehaviour
    {
        public Vector3[] routePoints;
        public Vector3[] pitPoints;

        private void OnDrawGizmos()
        {
            if (routePoints != null && routePoints.Length >= 2)
            {
                Gizmos.color = new Color(0.15f, 0.90f, 1.0f, 0.70f);
                for (int i = 0; i < routePoints.Length; i++)
                {
                    Vector3 a = routePoints[i];
                    Vector3 b = routePoints[(i + 1) % routePoints.Length];
                    Gizmos.DrawLine(a + Vector3.up * 0.25f, b + Vector3.up * 0.25f);
                }
            }

            if (pitPoints != null && pitPoints.Length >= 2)
            {
                Gizmos.color = new Color(1.0f, 0.72f, 0.12f, 0.85f);
                for (int i = 0; i < pitPoints.Length - 1; i++)
                {
                    Gizmos.DrawLine(pitPoints[i] + Vector3.up * 0.30f, pitPoints[i + 1] + Vector3.up * 0.30f);
                }
            }
        }
    }
}
