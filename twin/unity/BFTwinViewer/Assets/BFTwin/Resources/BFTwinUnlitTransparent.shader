// Alpha-blended unlit vertex colours, both sides (the revolved cohesive-zone surface). Loaded with Resources.Load.
Shader "BFTwin/UnlitTransparent"
{
    Properties { _Color ("Color", Color) = (1, 1, 1, 0.35) }
    SubShader
    {
        Tags { "RenderType" = "Transparent" "Queue" = "Transparent" "IgnoreProjector" = "True" }
        Cull Off
        ZWrite Off
        Blend SrcAlpha OneMinusSrcAlpha
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "BFTwinCommon.cginc"
            ENDCG
        }
    }
}
