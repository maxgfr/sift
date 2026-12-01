//! Memory limits imposed by Linux control groups.
//!
//! A container started with `docker run --memory=2g` on a 64 GB host reads 64 GB from
//! `/proc/meminfo`: the kernel reports the machine, not the box the process was put in.
//! Plan a fit against that and the model is OOM-killed while loading. The binding figure
//! is the cgroup's, and this module finds it.
//!
//! Written against a root directory rather than `/`, so the reader is tested on fixture
//! trees on every OS — none of which needs to be Linux, or inside a container.

use std::path::{Path, PathBuf};

/// Limits at or above this are "no limit": cgroup v1 writes `PAGE_COUNTER_MAX`, a number
/// near 2^63, rather than a word.
const UNLIMITED_FROM: u64 = 1 << 62;

/// The memory limit binding this process, and what is left under it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupMemory {
    /// The tightest limit on the way from this process's cgroup to the root.
    pub limit: u64,
    /// What a new allocation could still have before some limit binds, when the kernel
    /// says what is charged. See [`walk`].
    pub available: Option<u64>,
}

impl CgroupMemory {
    /// What a new allocation could still have before the limit binds.
    pub fn headroom(&self) -> Option<u64> {
        self.available
    }
}

/// Find the memory limit for this process under `root` (`/` in production).
///
/// Handles both hierarchies. v2 names one unified cgroup (`0::/path`) whose `memory.max`
/// holds the limit; v1 names a `memory` controller path whose `memory.limit_in_bytes`
/// does. Either way every ancestor is checked too, because a parent's limit binds its
/// children — and inside a container the path the kernel names is the host's, which is
/// not mounted, so only the container's own root exists to be read.
pub fn memory_limit(root: &Path) -> Option<CgroupMemory> {
    let membership = std::fs::read_to_string(root.join("proc/self/cgroup")).ok()?;
    let fs = root.join("sys/fs/cgroup");

    for line in membership.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if id == "0" && controllers.is_empty() {
            if let Some(m) = walk(&fs, path, &V2) {
                return Some(m);
            }
        } else if controllers.split(',').any(|c| c == "memory") {
            if let Some(m) = walk(&fs.join("memory"), path, &V1) {
                return Some(m);
            }
        }
    }
    None
}

/// Where one cgroup hierarchy keeps the figures [`walk`] reads.
struct Files {
    limit: &'static str,
    usage: &'static str,
    /// The `memory.stat` key for inactive file pages, counted over the whole subtree as the
    /// usage is.
    inactive_file: &'static str,
}

const V2: Files = Files {
    limit: "memory.max",
    usage: "memory.current",
    inactive_file: "inactive_file",
};

const V1: Files = Files {
    limit: "memory.limit_in_bytes",
    usage: "memory.usage_in_bytes",
    inactive_file: "total_inactive_file",
};

/// The tightest limit from `mount/path` up to `mount`, and the least room left under any
/// of them.
///
/// Room is measured level by level: a parent's limit covers everything charged to the
/// parent, its other children included, so the leaf's own usage says nothing about how
/// close the parent is to its cap. And it is measured against the working set, not the raw
/// charge: the usage figure includes page cache, and inactive file pages are what the
/// kernel reclaims before it OOM-kills anything — a container that has just read a model
/// file is charged for it without being short of memory. Subtracting them is how Docker,
/// cAdvisor and the kubelet arrive at the working set.
fn walk(mount: &Path, path: &str, files: &Files) -> Option<CgroupMemory> {
    let mut dir: PathBuf = mount.join(path.trim_start_matches('/'));
    let mut limit: Option<u64> = None;
    let mut available: Option<u64> = None;
    loop {
        if let Some(l) = read_limit(&dir.join(files.limit)) {
            limit = Some(limit.map_or(l, |cur| cur.min(l)));
            if let Some(used) = read_u64(&dir.join(files.usage)) {
                let reclaimable = read_stat(&dir.join("memory.stat"), files.inactive_file);
                let room = l.saturating_sub(used.saturating_sub(reclaimable.unwrap_or(0)));
                available = Some(available.map_or(room, |cur| cur.min(room)));
            }
        }
        if dir == mount || !dir.pop() || !dir.starts_with(mount) {
            break;
        }
    }
    limit.map(|limit| CgroupMemory { limit, available })
}

/// One `key value` line of a `memory.stat` file.
fn read_stat(path: &Path, key: &str) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(' ')?;
            (k == key).then(|| v.trim().parse().ok()).flatten()
        })
}

/// A limit file's value, or `None` for "max", "unlimited" or a missing file.
fn read_limit(path: &Path) -> Option<u64> {
    read_u64(path).filter(|&v| v > 0 && v < UNLIMITED_FROM)
}

fn read_u64(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, rel: &str, text: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    #[test]
    fn a_v2_container_limit_is_read_from_its_own_root() {
        // Inside a container with a cgroup namespace: `0::/`, and the limit at the root.
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "proc/self/cgroup", "0::/\n");
        write(d.path(), "sys/fs/cgroup/memory.max", "2147483648\n");
        write(d.path(), "sys/fs/cgroup/memory.current", "104857600\n");
        let m = memory_limit(d.path()).expect("limited");
        assert_eq!(m.limit, 2 << 30);
        assert_eq!(m.headroom(), Some((2 << 30) - (100 << 20)));
    }

    #[test]
    fn a_v2_parent_limit_binds_a_child_with_none() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "proc/self/cgroup", "0::/app.slice/job.scope\n");
        write(
            d.path(),
            "sys/fs/cgroup/app.slice/memory.max",
            "4294967296\n",
        );
        write(
            d.path(),
            "sys/fs/cgroup/app.slice/job.scope/memory.max",
            "max\n",
        );
        assert_eq!(memory_limit(d.path()).unwrap().limit, 4 << 30);
    }

    #[test]
    fn a_v1_limit_is_found_even_when_the_named_path_is_not_mounted() {
        // cgroup v1 in Docker: /proc/self/cgroup names the host's path, which the
        // container cannot see; its own cgroup is mounted at the controller root.
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "proc/self/cgroup",
            "12:cpu,cpuacct:/docker/abc\n7:memory:/docker/abc\n",
        );
        write(
            d.path(),
            "sys/fs/cgroup/memory/memory.limit_in_bytes",
            "2147483648\n",
        );
        write(
            d.path(),
            "sys/fs/cgroup/memory/memory.usage_in_bytes",
            "1048576\n",
        );
        let m = memory_limit(d.path()).expect("limited");
        assert_eq!(m.limit, 2 << 30);
        assert_eq!(m.headroom(), Some((2 << 30) - (1 << 20)));
    }

    #[test]
    fn no_limit_is_none_rather_than_a_huge_number() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "proc/self/cgroup", "0::/user.slice\n");
        write(d.path(), "sys/fs/cgroup/user.slice/memory.max", "max\n");
        assert_eq!(memory_limit(d.path()), None);

        let v1 = tempfile::tempdir().unwrap();
        write(v1.path(), "proc/self/cgroup", "4:memory:/\n");
        write(
            v1.path(),
            "sys/fs/cgroup/memory/memory.limit_in_bytes",
            "9223372036854771712\n",
        );
        assert_eq!(
            memory_limit(v1.path()),
            None,
            "PAGE_COUNTER_MAX is not a limit"
        );
    }

    #[test]
    fn page_cache_the_kernel_can_reclaim_is_not_counted_as_used() {
        // A container limited to 8 GiB that has just read a 6 GiB model file: the file's
        // pages are charged to the cgroup, so `memory.current` sits near the limit, but the
        // kernel reclaims inactive file pages before it OOM-kills anything. Counting them
        // as used left 0.5 GiB of headroom and told the user nothing fits.
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "proc/self/cgroup", "0::/\n");
        write(d.path(), "sys/fs/cgroup/memory.max", "8589934592\n");
        write(d.path(), "sys/fs/cgroup/memory.current", "8053063680\n"); // 7.5 GiB
        write(
            d.path(),
            "sys/fs/cgroup/memory.stat",
            "anon 1073741824\nfile 6979321856\nactive_file 536870912\ninactive_file 6442450944\n",
        );
        let m = memory_limit(d.path()).expect("limited");
        assert_eq!(m.limit, 8 << 30);
        // 8 GiB - (7.5 GiB charged - 6 GiB inactive file).
        assert_eq!(m.headroom(), Some((8 << 30) - (1536 << 20)));

        // cgroup v1 names the hierarchical figure `total_inactive_file`.
        let v1 = tempfile::tempdir().unwrap();
        write(v1.path(), "proc/self/cgroup", "7:memory:/docker/abc\n");
        write(
            v1.path(),
            "sys/fs/cgroup/memory/memory.limit_in_bytes",
            "2147483648\n",
        );
        write(
            v1.path(),
            "sys/fs/cgroup/memory/memory.usage_in_bytes",
            "2000000000\n",
        );
        write(
            v1.path(),
            "sys/fs/cgroup/memory/memory.stat",
            "cache 1900000000\ninactive_file 5\ntotal_inactive_file 1500000000\n",
        );
        let m = memory_limit(v1.path()).expect("limited");
        assert_eq!(m.headroom(), Some(2_147_483_648 - 500_000_000));
    }

    #[test]
    fn a_parent_limit_is_measured_against_the_parent_usage() {
        // A slice capped at 8 GiB whose other members use 7 GiB: this process's own scope
        // uses 100 MiB, but only 1 GiB is left under the cap that binds. Subtracting the
        // leaf's usage from the parent's limit reported nearly 8 GiB free.
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "proc/self/cgroup",
            "0::/user.slice/session.scope\n",
        );
        write(
            d.path(),
            "sys/fs/cgroup/user.slice/memory.max",
            "8589934592\n",
        );
        write(
            d.path(),
            "sys/fs/cgroup/user.slice/memory.current",
            "7516192768\n",
        );
        write(
            d.path(),
            "sys/fs/cgroup/user.slice/session.scope/memory.max",
            "max\n",
        );
        write(
            d.path(),
            "sys/fs/cgroup/user.slice/session.scope/memory.current",
            "104857600\n",
        );
        let m = memory_limit(d.path()).expect("limited");
        assert_eq!(m.limit, 8 << 30);
        assert_eq!(m.headroom(), Some(1 << 30));
    }

    #[test]
    fn a_machine_without_cgroups_is_none() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(memory_limit(d.path()), None);
    }
}
