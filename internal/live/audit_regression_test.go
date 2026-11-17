package live

import (
	"context"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"imgsearch/internal/stats"
)

func TestLiveJoinDoesNotConsumeBroadcast(t *testing.T) {
	for _, includeNSFW := range []bool{false, true} {
		t.Run(fmt.Sprint(includeNSFW), func(t *testing.T) {
			dbConn := setupLiveDB(t)
			handler := &Handler{DB: dbConn, ModelID: 1, Interval: 400 * time.Millisecond, ImagesLimit: 10}
			srv := httptest.NewServer(NewHandler(handler))
			defer srv.Close()
			url := "ws" + strings.TrimPrefix(srv.URL, "http") + fmt.Sprintf("?include_nsfw=%t", includeNSFW)
			a, _, err := websocket.DefaultDialer.Dial(url, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer a.Close()
			var before Snapshot
			if err := a.ReadJSON(&before); err != nil {
				t.Fatal(err)
			}
			if _, err := dbConn.Exec(`UPDATE images SET original_name='changed.jpg' WHERE id=1`); err != nil {
				t.Fatal(err)
			}
			b, _, err := websocket.DefaultDialer.Dial(url, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer b.Close()
			var joined Snapshot
			if err := b.ReadJSON(&joined); err != nil {
				t.Fatal(err)
			}
			if joined.SentAt == before.SentAt {
				t.Fatal("new client did not rebuild cache")
			}
			a.SetReadDeadline(time.Now().Add(3 * handler.Interval))
			var pushed Snapshot
			if err := a.ReadJSON(&pushed); err != nil {
				t.Fatalf("existing client missed update: %v", err)
			}
			found := false
			for _, image := range pushed.Images.Images {
				if image.OriginalName == "changed.jpg" {
					found = true
				}
			}
			if !found {
				t.Fatal("existing client received old media data")
			}
		})
	}
}

func TestLiveTimeOnlyStatsRefresh(t *testing.T) {
	conn := setupLiveDB(t)
	if _, err := conn.Exec(`UPDATE index_jobs SET state='pending',run_after=datetime('now','+1 second') WHERE image_id=1; UPDATE index_jobs SET state='leased',leased_until=datetime('now','+1 second') WHERE image_id=2`); err != nil {
		t.Fatal(err)
	}
	h := newHub(conn, 1, 20*time.Millisecond, 10, 0)
	inclusive, _, err := h.snapshot(context.Background(), true)
	if err != nil {
		t.Fatal(err)
	}
	first, _, err := h.snapshot(context.Background(), false)
	if err != nil {
		t.Fatal(err)
	}
	if first.Stats.Queue.Runnable != 0 {
		t.Fatalf("initial runnable: %+v", first.Stats.Queue)
	}
	time.Sleep(1500 * time.Millisecond)
	cached, fresh, err := h.snapshot(context.Background(), false)
	if err != nil {
		t.Fatal(err)
	}
	actual, err := stats.Collect(context.Background(), conn, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !fresh || cached.Stats.Queue != actual.Queue || actual.Queue.Runnable != 2 {
		t.Fatalf("fresh=%v cached=%+v actual=%+v", fresh, cached.Stats.Queue, actual.Queue)
	}
	if cached.Stats.JobKinds["embed_image"] != actual.JobKinds["embed_image"] {
		t.Fatal("job-kind stats are stale")
	}
	if first.Stats.Queue.Runnable != 0 {
		t.Fatal("refresh mutated previous snapshot")
	}
	if inclusive.Stats.Queue.Runnable != 0 {
		t.Fatal("refresh mutated another visibility variant")
	}
	inclusiveUpdated, _, err := h.snapshot(context.Background(), true)
	if err != nil {
		t.Fatal(err)
	}
	if inclusiveUpdated.Stats.Queue.Runnable != 2 {
		t.Fatal("inclusive variant did not refresh")
	}
	if inclusiveUpdated == cached {
		t.Fatal("visibility variants share a snapshot")
	}
	if h.computations != 2 {
		t.Fatalf("time rebuilt media lists: %d", h.computations)
	}
}
