"""Hotel selections, bookings and GridFS PDFs against MongoDB (throwaway db; skipped if down)."""
import os
import uuid

import pytest
from bson import ObjectId
from dotenv import dotenv_values
from pymongo.errors import PyMongoError

from agents.hotel_agent import RecommendedHotel, StayDetails
from agents.hotel_agent.booking import BookedRoom, BookingDetails, PrebookResult
from services import booking_repository as repo
from services.booking_pdf import generate_booking_confirmation_pdf
from services.database import ensure_indexes, get_db

USER, OTHER = ObjectId(), ObjectId()
CONV = ObjectId()


@pytest.fixture
def db():
    uri = os.getenv("MONGODB_URI") or dotenv_values(".env").get("MONGODB_URI") or ""
    try:
        database = get_db(uri, f"travel_agent_booking_test_{uuid.uuid4().hex[:8]}")
    except PyMongoError:
        database = None
    if database is None:
        pytest.skip("MongoDB not reachable")
    ensure_indexes(database)
    yield database
    database.client.drop_database(database.name)


def hotel(hid="lp1", name="Lake Palace", rank=1):
    return RecommendedHotel(hid, name, rank, 92, "Lakeside", 5.0, 9.1, 800, "Pichola", "Udaipur",
                            None, 1.4, "Iconic")


STAY = StayDetails("2027-01-10", "2027-01-12", adults=2, rooms=1, currency="INR")


def details(status="CONFIRMED", booking_id="bk-1"):
    return BookingDetails(
        booking_id=booking_id, status=status, sandbox=True, hotel_name="Lake Palace",
        hotel_address="Lake Pichola", hotel_phone=None, check_in="2027-01-10",
        check_out="2027-01-12", check_in_time="14:00", check_out_time="12:00", adults=2,
        children=0, rooms=[BookedRoom("Lake View", "Breakfast", 2, 0, ["Asha Patel"])],
        holder_name="Asha Patel", holder_email="asha@example.com", holder_phone=None,
        total=40000.0, currency="INR", payment_status="succeeded",
        hotel_confirmation_code="HC-9", refundable=True, last_free_cancellation="2027-01-05",
        cancellation_rules=[], remarks=[])


def counts(db):
    return {c: db[c].count_documents({}) for c in
            ("bookings", "booking_documents", "booking_pdfs.files")}


def test_selection_is_stored_updated_and_scoped_to_user(db):
    first = repo.record_hotel_selection(db, user_id=USER, conversation_id=CONV, thread_id="t-1",
                                        hotel=hotel(), stay=STAY)
    assert (first.hotel_id, first.hotel_name, first.status) == ("lp1", "Lake Palace", "selected")
    assert (first.check_in, first.adults, first.currency) == ("2027-01-10", 2, "INR")

    repo.record_hotel_selection(db, user_id=USER, conversation_id=CONV, thread_id="t-1",
                                hotel=hotel("lp2", "Oberoi", 2), stay=STAY)
    again = repo.record_hotel_selection(db, user_id=USER, conversation_id=CONV,
                                        thread_id="t-1", hotel=hotel(), stay=STAY)
    assert again.id == first.id                               # same hotel: updated, not duplicated
    assert db.hotel_selections.count_documents({}) == 2
    assert repo.get_selected_hotel(db, user_id=USER, conversation_id=CONV).hotel_id == "lp1"
    assert repo.get_selected_hotel(db, user_id=OTHER, conversation_id=CONV) is None

    prebook = PrebookResult("pb-1", "lp1", "Lake Palace", "Lake View", "Breakfast",
                            "2027-01-10", "2027-01-12", 40000.0, "INR", True, 1, False, False)
    repo.record_selected_room(db, conversation_id=CONV, prebook=prebook, offer_id="offer-lv")
    held = repo.get_selected_hotel(db, user_id=USER, conversation_id=CONV)
    assert held.status == "room_held" and held.room.room_name == "Lake View"
    assert held.room.offer_id == "offer-lv" and held.room.price == 40000.0

    # selecting / holding a room is not a booking: no booking record, no PDF
    assert counts(db) == {"bookings": 0, "booking_documents": 0, "booking_pdfs.files": 0}


def test_unconfirmed_booking_is_not_stored(db):
    with pytest.raises(ValueError, match="not confirmed"):
        repo.save_confirmed_booking(db, user_id=USER, conversation_id=CONV, thread_id="t-1",
                                    details=details(status="CANCELED"))
    assert counts(db)["bookings"] == 0


def test_confirmed_booking_and_pdf_are_stored_once(db):
    repo.record_hotel_selection(db, user_id=USER, conversation_id=CONV, thread_id="t-1",
                                hotel=hotel(), stay=STAY)
    booking = repo.save_confirmed_booking(db, user_id=USER, conversation_id=CONV,
                                          thread_id="t-1", details=details(), hotel_id="lp1")
    assert (booking.provider_booking_id, booking.status, booking.confirmed) == \
        ("bk-1", "CONFIRMED", True)
    assert (booking.title, booking.total, booking.item_id) == ("Lake Palace", 40000.0, "lp1")
    assert repo.get_selected_hotel(db, user_id=USER, conversation_id=CONV).status == "booked"

    pdf = generate_booking_confirmation_pdf(details())
    doc = repo.store_booking_pdf(db, booking, pdf)
    assert doc.source == "app_confirmation" and "not a supplier voucher" in doc.label
    assert doc.size == len(pdf) and doc.bucket == "booking_pdfs"
    stored = db["booking_pdfs.files"].find_one({"_id": doc.file_id})
    assert stored["length"] == len(pdf)
    assert "pdf" not in db.bookings.find_one({"_id": booking.id})          # no binary in record

    # duplicate confirmation callback / retry: same booking, same PDF, nothing duplicated
    again = repo.save_confirmed_booking(db, user_id=USER, conversation_id=CONV,
                                        thread_id="t-1", details=details(), hotel_id="lp1")
    assert again.id == booking.id
    assert repo.store_booking_pdf(db, again, pdf).id == doc.id
    assert counts(db) == {"bookings": 1, "booking_documents": 1, "booking_pdfs.files": 1}


def test_bookings_and_pdfs_are_only_readable_by_their_owner(db):
    booking = repo.save_confirmed_booking(db, user_id=USER, conversation_id=CONV,
                                          thread_id="t-1", details=details())
    pdf = generate_booking_confirmation_pdf(details())
    repo.store_booking_pdf(db, booking, pdf)

    assert repo.get_booking_pdf(db, user_id=USER, booking_id=booking.id) == pdf
    assert repo.get_booking_pdf(db, user_id=OTHER, booking_id=booking.id) is None
    assert [b.id for b in repo.list_bookings(db, user_id=USER, conversation_id=CONV)] == [booking.id]
    assert repo.list_bookings(db, user_id=OTHER) == []
    with pytest.raises(ValueError, match="another user"):
        repo.save_confirmed_booking(db, user_id=OTHER, conversation_id=CONV, thread_id="t-9",
                                    details=details())

    restored = repo.booking_details(booking)                 # round-trip for display
    assert restored.is_confirmed and restored.rooms[0].room_type == "Lake View"


def test_new_collections_get_their_indexes(db):
    assert "provider_booking_unique" in db.bookings.index_information()
    assert "booking_source_unique" in db.booking_documents.index_information()
    assert "conversation_hotel_unique" in db.hotel_selections.index_information()


# ── Flight bookings (same collection, booking_type "flight") ─────────────────

def flight_details(status="CONFIRMED"):
    import json
    from pathlib import Path

    from agents.flight_agent.booking import parse_booking
    name = "get_booking" if status == "CONFIRMED" else "book"
    raw = json.loads((Path(__file__).parent / "fixtures" / "liteapi_flights" / f"{name}.json")
                     .read_text())["data"]
    return parse_booking(raw[0] if isinstance(raw, list) else raw, sandbox=True)


def test_confirmed_flight_booking_is_stored_once_with_its_pdf_and_restored(db):
    from services.booking_pdf import generate_flight_confirmation_pdf

    d = flight_details()
    first = repo.save_confirmed_flight_booking(db, user_id=USER, conversation_id=CONV,
                                               thread_id="t-1", details=d)
    again = repo.save_confirmed_flight_booking(db, user_id=USER, conversation_id=CONV,
                                               thread_id="t-1", details=d)
    assert first.id == again.id and first.booking_type == "flight"
    assert (first.title, first.start_date, first.end_date) == (
        "Flight PNQ → BOM (round trip)", "2026-12-14", "2026-12-16")
    assert (first.total, first.currency, first.item_id) == (11157.82, "INR", "FH-26B-CJ9AORMQ")
    repo.store_booking_pdf(db, first, generate_flight_confirmation_pdf(d))
    repo.store_booking_pdf(db, first, generate_flight_confirmation_pdf(d))
    assert counts(db) == {"bookings": 1, "booking_documents": 1, "booking_pdfs.files": 1}

    [listed] = repo.list_bookings(db, user_id=USER, conversation_id=CONV)
    assert repo.booking_details(listed) == d                        # restored as a flight
    assert repo.get_booking_pdf(db, user_id=USER, booking_id=listed.id).startswith(b"%PDF")


def test_unconfirmed_or_foreign_flight_booking_is_refused(db):
    with pytest.raises(ValueError, match="not confirmed"):
        repo.save_confirmed_flight_booking(db, user_id=USER, conversation_id=CONV,
                                           thread_id="t-1",
                                           details=flight_details("PENDING_CONFIRMATION"))
    repo.save_confirmed_flight_booking(db, user_id=USER, conversation_id=CONV, thread_id="t-1",
                                       details=flight_details())
    with pytest.raises(ValueError, match="another user"):
        repo.save_confirmed_flight_booking(db, user_id=OTHER, conversation_id=CONV,
                                           thread_id="t-2", details=flight_details())
    assert counts(db)["bookings"] == 1
