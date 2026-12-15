// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Multimodal media URL SSRF & local file:// access boundary checks.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use reqwest::Url;

/// Security policy governing remote URL fetches and `file://` media reads in multimodal inputs.
#[derive(Debug, Clone, Default)]
pub struct MediaSecurityPolicy {
    /// Canonicalized directory allowlist for `file://` media paths. Empty disables `file://` reads.
    pub allowed_local_dirs: Vec<PathBuf>,
    /// When `false` (secure default), blocks loopback, RFC1918, link-local, metadata, and `.local` hosts.
    pub allow_private_urls: bool,
}

impl MediaSecurityPolicy {
    pub fn with_allowed_dirs(dirs: Vec<PathBuf>, allow_private_urls: bool) -> Self {
        let allowed_local_dirs = dirs
            .into_iter()
            .filter_map(|p| std::fs::canonicalize(&p).ok().or(Some(p)))
            .collect();
        Self {
            allowed_local_dirs,
            allow_private_urls,
        }
    }
}

fn is_private_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_multicast()
        || ip.is_documentation()
        // Shared CGNAT (100.64.0.0/10), "this network" (0.0.0.0/8),
        // IETF protocol assignments (192.0.0.0/24), benchmarking (198.18.0.0/15),
        // and reserved/future-use (240.0.0.0/4).
        || (o[0] == 100 && (o[1] & 0xC0) == 64)
        || o[0] == 0
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        || (o[0] == 198 && (o[1] & 0xFE) == 18)
        || o[0] >= 240
}

fn is_private_v6(ip: Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
        return true;
    }
    if let Some(v4) = ip.to_ipv4_mapped().or_else(|| ip.to_ipv4()) {
        return is_private_v4(v4);
    }
    let segs = ip.segments();
    // NAT64 well-known (64:ff9b::/96) and local-use (64:ff9b:1::/48)
    if segs[0] == 0x0064
        && segs[1] == 0xff9b
        && ((segs[2] == 0 && segs[3] == 0 && segs[4] == 0 && segs[5] == 0) || segs[2] == 1)
    {
        return true;
    }
    // 6to4 (2002::/16): inspect embedded IPv4 address
    if segs[0] == 0x2002 {
        let v4 = Ipv4Addr::new(
            (segs[1] >> 8) as u8,
            segs[1] as u8,
            (segs[2] >> 8) as u8,
            segs[2] as u8,
        );
        if is_private_v4(v4) {
            return true;
        }
    }
    // Teredo (2001:0000::/32), documentation (2001:db8::/32), benchmarking (2001:2::/48),
    // discard-only (100::/64), unique-local (fc00::/7), link-local (fe80::/10),
    // and deprecated site-local (fec0::/10).
    (segs[0] == 0x2001 && (matches!(segs[1], 0 | 0x0db8) || (segs[1] == 2 && segs[2] == 0)))
        || (segs[0] == 0x0100 && segs[1] == 0 && segs[2] == 0 && segs[3] == 0)
        || (segs[0] & 0xfe00) == 0xfc00
        || (segs[0] & 0xffc0) == 0xfe80
        || (segs[0] & 0xffc0) == 0xfec0
}

pub fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => is_private_v6(v6),
    }
}

/// Parsed and SSRF-validated `http(s)://` media URL ready for pinned DNS resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedRemoteUrl {
    pub url: Url,
    pub host: String,
    pub port: u16,
    pub literal_ip: Option<IpAddr>,
}

/// Rejects raw authority smuggling characters (`\` and `@`) and control chars prior to URL parsing.
fn reject_raw_authority_hazards(raw_url: &str) -> Result<()> {
    if raw_url.chars().any(char::is_control) {
        bail!("remote media URL contains forbidden control characters");
    }
    let Some((_, after_scheme)) = raw_url.split_once("://") else {
        bail!("remote media URL '{raw_url}' is missing '://'");
    };
    let raw_authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if raw_authority.contains('\\') {
        bail!("remote media URL '{raw_url}' contains forbidden backslash in authority");
    }
    if raw_authority.contains('@') {
        bail!("remote media URL '{raw_url}' must not contain userinfo credentials");
    }
    Ok(())
}

/// Parses and validates an `http(s)://` media URL against SSRF rules (loopback / private IP / metadata).
pub fn parse_and_validate_remote_media_url(
    url: &str,
    policy: &MediaSecurityPolicy,
) -> Result<ValidatedRemoteUrl> {
    reject_raw_authority_hazards(url)?;
    let parsed =
        Url::parse(url).map_err(|e| anyhow::anyhow!("invalid remote media URL '{url}': {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        bail!(
            "unsupported remote URL scheme '{}' in '{url}'",
            parsed.scheme()
        );
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("remote media URL '{url}' must not contain userinfo credentials");
    }
    let Some(raw_host) = parsed.host_str() else {
        bail!("remote media URL '{url}' is missing a host");
    };
    let host_unbracketed = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw_host)
        .to_ascii_lowercase();
    if host_unbracketed.is_empty() {
        bail!("remote media URL '{url}' has empty host");
    }
    let port = parsed
        .port_or_known_default()
        .ok_or_else(|| anyhow::anyhow!("remote media URL '{url}' has unknown port"))?;
    let trimmed = host_unbracketed.trim_end_matches('.');
    let literal_ip = trimmed.parse::<IpAddr>().ok();

    if !policy.allow_private_urls {
        if trimmed == "localhost"
            || trimmed.ends_with(".localhost")
            || trimmed.ends_with(".local")
            || trimmed.ends_with(".internal")
            || trimmed == "metadata.google.internal"
            || trimmed == "metadata.goog"
        {
            bail!(
                "blocked private/internal remote media host '{host_unbracketed}' (pass --allow-private-media-urls to opt in)"
            );
        }
        if let Some(ip) = literal_ip
            && is_private_ip(ip)
        {
            bail!(
                "blocked private/loopback remote media IP '{ip}' (pass --allow-private-media-urls to opt in)"
            );
        }
        if trimmed.chars().all(|c| c.is_ascii_digit())
            || trimmed.starts_with("0x")
            || trimmed.starts_with("0X")
        {
            bail!(
                "blocked numeric obfuscated media host '{host_unbracketed}' (pass --allow-private-media-urls to opt in)"
            );
        }
    }

    Ok(ValidatedRemoteUrl {
        url: parsed,
        host: host_unbracketed,
        port,
        literal_ip,
    })
}

/// Validates an `http(s)://` media URL against SSRF rules (loopback / private IP / cloud metadata).
pub fn validate_remote_media_url(url: &str, policy: &MediaSecurityPolicy) -> Result<()> {
    let _ = parse_and_validate_remote_media_url(url, policy)?;
    Ok(())
}

/// Verifies every DNS-resolved socket address against SSRF rules before connecting.
pub fn validate_resolved_addrs(
    host: &str,
    addrs: &[SocketAddr],
    policy: &MediaSecurityPolicy,
) -> Result<()> {
    if addrs.is_empty() {
        bail!("DNS resolution for remote media host '{host}' returned no addresses");
    }
    if policy.allow_private_urls {
        return Ok(());
    }
    for addr in addrs {
        if is_private_ip(addr.ip()) {
            bail!(
                "blocked remote media host '{host}' resolving to private/internal IP '{}' (pass --allow-private-media-urls to opt in)",
                addr.ip()
            );
        }
    }
    Ok(())
}

/// Validates a `file://` media path against `policy.allowed_local_dirs` after canonicalization.
pub fn validate_local_media_path(raw_path: &str, policy: &MediaSecurityPolicy) -> Result<PathBuf> {
    if policy.allowed_local_dirs.is_empty() {
        bail!(
            "local file:// media access is disabled by default (pass --allowed-local-media-path <DIR> to allow)"
        );
    }
    let canonical = std::fs::canonicalize(Path::new(raw_path))
        .map_err(|e| anyhow::anyhow!("failed to resolve local media path '{raw_path}': {e}"))?;
    let allowed = policy.allowed_local_dirs.iter().any(|root| {
        let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
        canonical.starts_with(&canon_root)
    });
    if !allowed {
        bail!(
            "local media path '{}' is outside configured --allowed-local-media-path directories",
            canonical.display()
        );
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_ssrf_and_allows_public_urls_by_default() {
        let policy = MediaSecurityPolicy::default();
        assert!(validate_remote_media_url("https://example.com/a.png", &policy).is_ok());
        assert!(validate_remote_media_url("https://8.8.8.8/img.jpg", &policy).is_ok());
        assert!(validate_remote_media_url("http://127.0.0.1:8080/x.png", &policy).is_err());
        assert!(validate_remote_media_url("http://localhost/x.png", &policy).is_err());
        assert!(validate_remote_media_url("http://169.254.169.254/latest", &policy).is_err());
        assert!(validate_remote_media_url("http://10.10.3.11/x.png", &policy).is_err());
        assert!(validate_remote_media_url("http://192.168.1.5/x.png", &policy).is_err());
        assert!(validate_remote_media_url("http://[::1]:18000/x.png", &policy).is_err());
        assert!(validate_remote_media_url("http://[::ffff:127.0.0.1]/x.png", &policy).is_err());
        assert!(validate_remote_media_url("http://2130706433/x.png", &policy).is_err());

        let permissive = MediaSecurityPolicy {
            allowed_local_dirs: Vec::new(),
            allow_private_urls: true,
        };
        assert!(validate_remote_media_url("http://127.0.0.1:8080/x.png", &permissive).is_ok());
        // Even permissive policy must reject userinfo & backslash authority smuggling.
        assert!(
            validate_remote_media_url("http://user:pass@127.0.0.1/x.png", &permissive).is_err()
        );
        assert!(
            validate_remote_media_url("http://127.0.0.1\\@example.com/x.png", &permissive).is_err()
        );
    }

    #[test]
    fn blocks_advanced_ssrf_bypasses_and_ipv6_ranges() {
        let policy = MediaSecurityPolicy::default();
        for blocked in [
            "ftp://example.com/a.png",
            "http://user:pass@example.com/a.png",
            "http://@8.8.8.8/a.png",
            "http://127.0.0.1\\@example.com/a.png",
            "http://example.com\\@127.0.0.1/a.png",
            "http://0177.0.0.1/a.png",
            "http://127.1/a.png",
            "http://0x7f000001/a.png",
            "http://100.64.0.1/a.png",
            "http://198.18.0.1/a.png",
            "http://192.0.2.1/a.png",
            "http://[::127.0.0.1]/a.png",
            "http://[::10.0.0.1]/a.png",
            "http://[64:ff9b::127.0.0.1]/a.png",
            "http://[64:ff9b::169.254.169.254]/a.png",
            "http://[2001:db8::1]/a.png",
            "http://[2002:7f00:1::]/a.png",
            "http://[fc00::1]/a.png",
            "http://[fe80::1]/a.png",
        ] {
            assert!(
                validate_remote_media_url(blocked, &policy).is_err(),
                "expected SSRF URL to be blocked: {blocked}"
            );
        }
        assert!(validate_remote_media_url("https://[2606:4700:4700::1111]/a.png", &policy).is_ok());

        // validate_resolved_addrs rejects mixed public + private DNS responses.
        let mixed = [
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8)), 443),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5)), 443),
        ];
        assert!(validate_resolved_addrs("rebind.example", &mixed, &policy).is_err());
        let public_only = [SocketAddr::new(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8)), 443)];
        assert!(validate_resolved_addrs("ok.example", &public_only, &policy).is_ok());
        assert!(validate_resolved_addrs("empty.example", &[], &policy).is_err());
    }

    #[test]
    fn blocks_local_file_unless_explicitly_allowlisted() {
        let tmp = std::env::temp_dir();
        let sample = tmp.join("onecat_media_policy_test.tmp");
        let _ = std::fs::write(&sample, b"ok");

        let denied = MediaSecurityPolicy::default();
        assert!(validate_local_media_path(&sample.to_string_lossy(), &denied).is_err());

        let allowed = MediaSecurityPolicy::with_allowed_dirs(vec![tmp.clone()], false);
        assert!(validate_local_media_path(&sample.to_string_lossy(), &allowed).is_ok());

        let _ = std::fs::remove_file(&sample);
    }
}
